package cli

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/registration"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// pqRegistrationArgs are the arguments of a pq-registration run over the ranges of the
// pq-keys tests.
func pqRegistrationArgs(extra ...string) []string {
	return append([]string{
		"pq-registration", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID),
		"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots,
	}, extra...)
}

func unhex(t *testing.T, s string) []byte {
	t.Helper()

	require.True(t, strings.HasPrefix(s, "0x"), s)

	raw, err := hex.DecodeString(s[2:])
	require.NoError(t, err)

	return raw
}

func parseRegistrations(t *testing.T, stdout string) []pqRegistrationOutput {
	t.Helper()

	lines := splitLines(stdout)
	entries := make([]pqRegistrationOutput, len(lines))

	for i, line := range lines {
		require.NoError(t, json.Unmarshal([]byte(line), &entries[i]), line)
	}

	return entries
}

func TestPQRegistrationCommand(t *testing.T) {
	requireLeanXMSS(t)

	stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs("--source-max", "2")...)
	require.Equal(t, 0, code, stderr)
	assert.Empty(t, stderr)

	entries := parseRegistrations(t, stdout)
	require.Len(t, entries, 2)

	seed, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	// The keys pq-keys writes over the same ranges are the keys that are registered.
	out := t.TempDir()

	_, keysStderr, code := runCLI(t.Context(), pqKeysArgs(out, "--source-max", "2",
		"--keystores=false", "--xmss-cache=false")...)
	require.Equal(t, 0, code, keysStderr)

	keys := requireFile(t, pqKeysBase(t, out, erc8517.RoleValidator)+".bin")

	for account, entry := range entries {
		assert.EqualValues(t, account, entry.Account)
		assert.Equal(t, erc8517.AccountPath(testChainID, erc8517.RoleValidator, uint64(account), 0), entry.Path)

		blsKey, err := blskey.DeriveSigning(seed, uint64(account))
		require.NoError(t, err)
		assert.Equal(t, blsKey.PubkeyHex(), entry.BLSPubkey)

		record := keys[account*keygen.KeyRecordSize:][:keygen.KeyRecordSize]
		pubkey := unhex(t, entry.XMSSPubkey)
		vrfData := unhex(t, entry.VRFData)
		signature := unhex(t, entry.Signature)

		assert.Equal(t, record[:40], pubkey)
		assert.Equal(t, record[40:80], vrfData)
		assert.Equal(t, append(pubkey, vrfData...), unhex(t, entry.PQData))
		require.Len(t, signature, xmss.SignatureSize)

		assert.EqualValues(t, 0, entry.LeafIndex)
		require.NotNil(t, entry.SweepThreshold)
		assert.EqualValues(t, 0, *entry.SweepThreshold)

		calldata := unhex(t, entry.Calldata)
		require.Len(t, calldata, 2394)
		assert.Equal(t, blsKey.Pubkey[:], calldata[:48])
		assert.Equal(t, unhex(t, entry.PQData), calldata[48:128])
		assert.Equal(t, []byte{0, 0}, calldata[128:130])
		assert.Equal(t, []byte{0, 0, 0, 0}, calldata[130:134])
		assert.Equal(t, signature, calldata[130:])

		message := registration.Message(testChainID, blsKey.Pubkey, [xmss.PublicKeySize]byte(pubkey))
		require.NoError(t, xmss.Verify(
			[xmss.PublicKeySize]byte(pubkey), message, [xmss.SignatureSize]byte(signature)))
	}

	t.Run("json list", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(),
			pqRegistrationArgs("--source-max", "2", "--as-json-list")...)
		require.Equal(t, 0, code, stderr)

		var list []pqRegistrationOutput

		require.NoError(t, json.Unmarshal([]byte(stdout), &list))
		assert.Equal(t, entries, list)
	})

	t.Run("other chain", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), "pq-registration", "--mnemonic", testMnemonic,
			"--chain-id", "1", "--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots,
			"--source-max", "1")
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.Equal(t, entries[0].BLSPubkey, entry.BLSPubkey, "the BLS keys have no chain level")
		assert.NotEqual(t, entries[0].XMSSPubkey, entry.XMSSPubkey)
	})

	t.Run("custom sweep threshold", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(),
			pqRegistrationArgs("--source-max", "1", "--sweep-threshold", "4660")...)
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.EqualValues(t, 0, entry.LeafIndex, "the proof is signed at the first leaf")
		require.NotNil(t, entry.SweepThreshold)
		assert.EqualValues(t, 0x1234, *entry.SweepThreshold)
		assert.Equal(t, []byte{0x34, 0x12}, unhex(t, entry.Calldata)[128:130])
		assert.Equal(t, []byte{0, 0, 0, 0}, unhex(t, entry.Calldata)[130:134])
		assert.Equal(t, []byte{0, 0, 0, 0}, unhex(t, entry.Signature)[:4])
	})

	t.Run("bls mnemonic", func(t *testing.T) {
		const other = "legal winner thank year wave sausage worth useful legal winner thank yellow"

		stdout, stderr, code := runCLI(t.Context(),
			pqRegistrationArgs("--source-max", "1", "--bls-mnemonic", other)...)
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.NotEqual(t, entries[0].BLSPubkey, entry.BLSPubkey)
		assert.Equal(t, entries[0].XMSSPubkey, entry.XMSSPubkey)
		assert.NotEqual(t, entries[0].Signature, entry.Signature, "the proof names the BLS key")

		// This and the proof of the first run are two signatures of one leaf: what the
		// command warns of when the BLS keys are not those of the mnemonic.
		assert.Contains(t, stderr, "level=warning")
		assert.Contains(t, stderr, "never register one post-quantum key for two BLS keys")
	})

	t.Run("builders", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), "pq-registration", "--mnemonic", testMnemonic,
			"--chain-id", strconv.Itoa(testChainID), "--role", "builder",
			"--xmss-leaves", "0:0", "--source-min", "3", "--source-max", "4")
		require.Equal(t, 0, code, stderr)

		list := parseRegistrations(t, stdout)
		require.Len(t, list, 1)

		entry := list[0]
		assert.EqualValues(t, 3, entry.Account)
		assert.Equal(t, erc8517.AccountPath(testChainID, erc8517.RoleBuilder, 3, 0), entry.Path)
		assert.Empty(t, entry.VRFData)
		assert.Nil(t, entry.SweepThreshold)
		assert.Equal(t, entry.XMSSPubkey, entry.PQData)
		assert.Len(t, unhex(t, entry.Calldata), 2352)
		assert.NotContains(t, stdout, "vrf_data")
		assert.NotContains(t, stdout, "sweep_threshold")
	})

	t.Run("no accounts", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs()...)
		require.Equal(t, 0, code, stderr)
		assert.Empty(t, stdout)
	})
}

// TestPQRegistrationCommandKeysLoc registers the keys pq-keys wrote: they are loaded from
// the files, not built, and give the requests of keys that are built.
func TestPQRegistrationCommandKeysLoc(t *testing.T) {
	requireLeanXMSS(t)

	// Two whole XMSS cache nodes, with the usual VRF range.
	const leaves = "0:2047"

	out := t.TempDir()

	_, stderr, code := runCLI(t.Context(), pqKeysArgs(out, "--source-max", "3",
		"--xmss-leaves", leaves, "--keystores=false", "--gpu", "off")...)
	require.Equal(t, 0, code, stderr)

	built, stderr, code := runCLI(t.Context(),
		pqRegistrationArgs("--source-max", "3", "--xmss-leaves", leaves)...)
	require.Equal(t, 0, code, stderr)

	t.Run("without the ranges", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), "pq-registration", "--mnemonic", testMnemonic,
			"--chain-id", strconv.Itoa(testChainID), "--source-max", "3", "--keys-loc", out)
		require.Equal(t, 0, code, stderr)
		assert.Empty(t, stderr)
		assert.Equal(t, built, stdout)
	})

	t.Run("with the ranges of the keys", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs("--source-min", "1",
			"--source-max", "2", "--xmss-leaves", leaves, "--keys-loc", out)...)
		require.Equal(t, 0, code, stderr)
		assert.Equal(t, splitLines(built)[1]+"\n", stdout)
	})

	// The keys of builders are in files of their own.
	builderOut := t.TempDir()

	_, stderr, code = runCLI(t.Context(), pqKeysArgs(builderOut, "--source-max", "1",
		"--role", "builder", "--xmss-leaves", leaves, "--keystores=false", "--gpu", "off")...)
	require.Equal(t, 0, code, stderr)

	t.Run("builders", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), "pq-registration", "--mnemonic", testMnemonic,
			"--chain-id", strconv.Itoa(testChainID), "--role", "builder", "--source-max", "1",
			"--keys-loc", builderOut)
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.Empty(t, entry.VRFData)
		assert.Len(t, unhex(t, entry.Calldata), 2352)
	})

	// Keys without VRF keys, and keys without tree caches.
	bareOut, noCacheOut := t.TempDir(), t.TempDir()

	_, stderr, code = runCLI(t.Context(), pqKeysArgs(bareOut, "--source-max", "1",
		"--xmss-leaves", leaves, "--keystores=false", "--vrf=false")...)
	require.Equal(t, 0, code, stderr)

	_, stderr, code = runCLI(t.Context(), pqKeysArgs(noCacheOut, "--source-max", "1",
		"--xmss-leaves", leaves, "--keystores=false", "--xmss-cache=false", "--gpu", "off")...)
	require.Equal(t, 0, code, stderr)

	base := pqKeysBase(t, out, erc8517.RoleValidator)

	errors := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "other leaves",
			args:   []string{"--source-max", "1", "--keys-loc", out, "--xmss-leaves", "0:15"},
			stderr: "--xmss-leaves selects 0:15, the keys of --keys-loc are over the leaves 0:2047",
		},
		{
			name:   "other slots",
			args:   []string{"--source-max", "1", "--keys-loc", out, "--vrf-slots", "0:15"},
			stderr: "--vrf-slots selects 0:15, the keys of --keys-loc are over the slots 0:262144",
		},
		{
			name: "an account that has no key",
			args: []string{"--source-min", "3", "--source-max", "4", "--keys-loc", out},
			stderr: "registration keys of account 3: " + base +
				".bin has no leanXMSS key of account 3",
		},
		{
			name:   "no keys of the builders",
			args:   []string{"--source-max", "1", "--keys-loc", out, "--role", "builder"},
			stderr: "bad --keys-loc: no keys of pq-keys for these accounts: ",
		},
		{
			name:   "no keys of the mnemonic",
			args:   []string{"--source-max", "1", "--keys-loc", t.TempDir()},
			stderr: "bad --keys-loc: no keys of pq-keys for these accounts: ",
		},
		{
			name:   "keys without VRF keys",
			args:   []string{"--source-max", "1", "--keys-loc", bareOut},
			stderr: "the keys of --keys-loc have no VRF keys: pq-keys ran with --vrf=false",
		},
		{
			name: "keys without tree caches",
			args: []string{"--source-max", "1", "--keys-loc", noCacheOut},
			stderr: "failed to get the leanXMSS key of account 0: no leanXMSS tree caches (" +
				pqKeysBase(t, noCacheOut, erc8517.RoleValidator) +
				".xmss): they are written by pq-keys --xmss-cache",
		},
	}

	for _, c := range errors {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{
				"pq-registration", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID),
			}, c.args...)

			stdout, stderr, code := runCLI(t.Context(), args...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Contains(t, stderr, c.stderr)
		})
	}

	t.Run("a tree cache of another key", func(t *testing.T) {
		// The cache of account 1 in the place of the cache of account 0: leanVM checks
		// a cache against the seed and the public key.
		tampered := t.TempDir()

		for _, ext := range []string{".bin", ".json", ".xmss"} {
			data := requireFile(t, base+ext)

			if ext == ".xmss" {
				size := len(data) / 3
				copy(data[:size], data[size:2*size])
			}

			require.NoError(t, os.WriteFile(
				pqKeysBase(t, tampered, erc8517.RoleValidator)+ext, data, 0o644))
		}

		stdout, stderr, code := runCLI(t.Context(), "pq-registration", "--mnemonic", testMnemonic,
			"--chain-id", strconv.Itoa(testChainID), "--source-max", "1", "--keys-loc", tampered)

		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Contains(t, stderr, "failed to get the leanXMSS key of account 0: load leanXMSS tree cache")
	})
}

func TestPQRegistrationCommandUnsupported(t *testing.T) {
	if xmss.Supported {
		t.Skip("this build has leanXMSS support")
	}

	stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs("--source-max", "1")...)

	assert.Equal(t, 1, code)
	assert.Empty(t, stdout)
	assert.Equal(t, xmss.ErrUnsupported.Error()+"\n", stderr)
}

func TestPQRegistrationCommandErrors(t *testing.T) {
	requireLeanXMSS(t)

	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "no chain ID",
			args:   []string{"pq-registration", "--mnemonic", testMnemonic, "--source-max", "1"},
			stderr: `required flag(s) "chain-id" not set`,
		},
		{
			name: "neither leaves nor keys",
			args: []string{
				"pq-registration", "--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
			},
			stderr: "set --xmss-leaves or --xmss-log-lifetime",
		},
		{
			name: "keys over all leaves that are not loaded",
			args: pqRegistrationArgs("--source-max", "1", "--xmss-leaves", "full"),
			stderr: "a key over all leaves takes more than a day to build: build the keys with " +
				"pq-keys and load them with --keys-loc",
		},
		{
			name:   "unknown role",
			args:   pqRegistrationArgs("--source-max", "1", "--role", "proposer"),
			stderr: `bad role: unknown role "proposer", expected validator or builder`,
		},
		{
			name:   "reversed range",
			args:   pqRegistrationArgs("--source-min", "2", "--source-max", "1"),
			stderr: "invalid range: source-max 1 is below source-min 2",
		},
		{
			name:   "no worker",
			args:   pqRegistrationArgs("--source-max", "1", "--max-parallel", "0"),
			stderr: "invalid max-parallel 0",
		},
		{
			name: "validators without slots",
			args: []string{
				"pq-registration", "--mnemonic", testMnemonic, "--chain-id", "1",
				"--xmss-leaves", testXMSSLeaves, "--source-max", "1",
			},
			stderr: "set --vrf-slots or --vrf-log-lifetime",
		},
		{
			name: "no mnemonic",
			args: []string{
				"pq-registration", "--chain-id", "1", "--xmss-leaves", testXMSSLeaves,
				"--vrf-slots", testVRFSlots, "--source-max", "1",
			},
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name:   "invalid bls mnemonic",
			args:   pqRegistrationArgs("--source-max", "1", "--bls-mnemonic", "abandon abandon"),
			stderr: "bad bls mnemonic: mnemonic is not valid",
		},
		{
			name: "chain ID 0",
			args: []string{
				"pq-registration", "--mnemonic", testMnemonic, "--chain-id", "0",
				"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots, "--source-max", "1",
			},
			stderr: `failed to derive account seed for path "m/5326/3600/0/0/0/0": ` +
				"chain ID 0 out of range [1, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), c.args...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr+"\n", stderr)
		})
	}
}

func TestPQRegistrationCommandCancelled(t *testing.T) {
	requireLeanXMSS(t)

	stdout, _, code := runCLI(cancelledContext(t), pqRegistrationArgs("--source-max", "1")...)

	assert.NotEqual(t, 0, code)
	assert.Empty(t, stdout)
}

func TestPQRegistrationFlags(t *testing.T) {
	cmd := findCommand(t, "pq-registration")

	assert.Equal(t, "pq-registration", cmd.Use)

	flags := localFlags(cmd)

	for _, name := range []string{
		"mnemonic", "passphrase", "bls-mnemonic", "chain-id", "role", "source-min", "source-max",
		"xmss-leaves", "vrf-slots", "xmss-log-lifetime", "vrf-log-lifetime", "keys-loc", "sweep-threshold", "max-parallel", "as-json-list", "generation", "devnet-pruning",
	} {
		assert.Contains(t, flags, name)
	}

	assert.Len(t, flags, 17)
	assert.Equal(t, "validator", flags["role"].def)
}

func TestPQRegistrationGenerations(t *testing.T) {
	requireLeanXMSS(t)
	out := t.TempDir()
	var first pqRegistrationOutput
	for _, gen := range []string{"0", "1"} {
		args := []string{"--devnet-pruning", "--generation", gen, "--source-max", "1", "--vrf-slots", "0:7"}
		_, stderr, code := runCLI(t.Context(), pqKeysArgs(out, append(args, "--gpu", "off")...)...)
		require.Equal(t, 0, code, stderr)
		stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs(append(args, "--keys-loc", out)...)...)
		require.Equal(t, 0, code, stderr)
		entries := parseRegistrations(t, stdout)
		require.Len(t, entries, 1)
		got := entries[0]
		require.True(t, strings.HasSuffix(got.Path, "/0/"+gen))
		if gen == "0" {
			first = got
		} else {
			assert.Equal(t, first.BLSPubkey, got.BLSPubkey)
			assert.NotEqual(t, first.XMSSPubkey, got.XMSSPubkey)
			assert.NotEqual(t, first.VRFData, got.VRFData)
		}
	}
	args := pqRegistrationArgs("--keys-loc", out, "--vrf-slots", "0:7", "--source-max", "1")
	stdout, stderr, code := runCLI(t.Context(), args...)
	require.NotZero(t, code)
	assert.Empty(t, stdout)
	assert.Contains(t, stderr, "--devnet-pruning")
	stdout, stderr, code = runCLI(t.Context(), append(args, "--devnet-pruning")...)
	require.Equal(t, 0, code, stderr)
	require.Equal(t, first, parseRegistrations(t, stdout)[0])

	// Losing a previously generated keystore must not enable native-only registration.
	ks := filepath.Join(out, "keys", first.XMSSPubkey, "voting-keystore.json")
	require.NoError(t, os.Remove(ks))
	for _, flag := range []string{"--devnet-pruning=false", "--devnet-pruning=true"} {
		stdout, stderr, code = runCLI(t.Context(), append(args, flag)...)
		require.NotZero(t, code)
		assert.Empty(t, stdout)
		assert.Contains(t, stderr, "voting-keystore.json")
	}
}
