package cli

import (
	"encoding/hex"
	"encoding/json"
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
		assert.Equal(t, erc8517.AccountPath(testChainID, erc8517.RoleValidator, uint64(account)), entry.Path)

		blsKey, err := blskey.DeriveSigning(seed, uint64(account))
		require.NoError(t, err)
		assert.Equal(t, blsKey.PubkeyHex(), entry.BLSPubkey)

		record := keys[account*keygen.KeyRecordSize:][:keygen.KeyRecordSize]
		pubkey := unhex(t, entry.XMSSPubkey)
		vrfData := unhex(t, entry.VRFData)
		signature := unhex(t, entry.Signature)

		assert.Equal(t, record[:36], pubkey)
		assert.Equal(t, record[36:68], vrfData, "the first 32 bytes of the VRF root")
		assert.Equal(t, append(pubkey, vrfData...), unhex(t, entry.PQData))
		require.Len(t, signature, xmss.SignatureSize)

		calldata := unhex(t, entry.Calldata)
		require.Len(t, calldata, 2010)
		assert.Equal(t, blsKey.Pubkey[:], calldata[:48])
		assert.Equal(t, unhex(t, entry.PQData), calldata[48:116])
		assert.Equal(t, signature, calldata[116:])

		message := registration.Message(testChainID, blsKey.Pubkey, [xmss.PublicKeySize]byte(pubkey))
		require.NoError(t, xmss.Verify(
			[xmss.PublicKeySize]byte(pubkey), message, [xmss.SignatureSize]byte(signature)))
	}

	t.Run("whole VRF root", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(),
			pqRegistrationArgs("--source-max", "1", "--vrf-data-bytes", "36")...)
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.Equal(t, keys[36:72], unhex(t, entry.VRFData))
		assert.Len(t, unhex(t, entry.PQData), 72)
		assert.Len(t, unhex(t, entry.Calldata), 2014)
		assert.Equal(t, entries[0].XMSSPubkey, entry.XMSSPubkey)
		assert.Equal(t, entries[0].Signature, entry.Signature)
	})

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

	t.Run("bls mnemonic", func(t *testing.T) {
		const other = "legal winner thank year wave sausage worth useful legal winner thank yellow"

		stdout, stderr, code := runCLI(t.Context(),
			pqRegistrationArgs("--source-max", "1", "--bls-mnemonic", other)...)
		require.Equal(t, 0, code, stderr)

		entry := parseRegistrations(t, stdout)[0]
		assert.NotEqual(t, entries[0].BLSPubkey, entry.BLSPubkey)
		assert.Equal(t, entries[0].XMSSPubkey, entry.XMSSPubkey)
		assert.NotEqual(t, entries[0].Signature, entry.Signature, "the proof names the BLS key")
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
		assert.Equal(t, erc8517.AccountPath(testChainID, erc8517.RoleBuilder, 3), entry.Path)
		assert.Empty(t, entry.VRFData)
		assert.Equal(t, entry.XMSSPubkey, entry.PQData)
		assert.Len(t, unhex(t, entry.Calldata), 1978)
		assert.NotContains(t, stdout, "vrf_data")
	})

	t.Run("no accounts", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), pqRegistrationArgs()...)
		require.Equal(t, 0, code, stderr)
		assert.Empty(t, stdout)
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
			name:   "no chain ID and no leaves",
			args:   []string{"pq-registration", "--mnemonic", testMnemonic, "--source-max", "1"},
			stderr: `required flag(s) "chain-id", "xmss-leaves" not set`,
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
			name: "leaves without leaf 0",
			args: pqRegistrationArgs("--source-max", "1", "--xmss-leaves", "1:15"),
			stderr: "bad --xmss-leaves: the proof of possession is signed at leaf 0, " +
				"which 1:15 does not contain",
		},
		{
			name: "validators without slots",
			args: []string{
				"pq-registration", "--mnemonic", testMnemonic, "--chain-id", "1",
				"--xmss-leaves", testXMSSLeaves, "--source-max", "1",
			},
			stderr: "--vrf-slots is not set",
		},
		{
			name:   "no VRF data",
			args:   pqRegistrationArgs("--source-max", "1", "--vrf-data-bytes", "0"),
			stderr: "bad --vrf-data-bytes 0: must be between 1 and 36",
		},
		{
			name:   "more VRF data than a root",
			args:   pqRegistrationArgs("--source-max", "1", "--vrf-data-bytes", "37"),
			stderr: "bad --vrf-data-bytes 37: must be between 1 and 36",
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
			stderr: `failed to derive account seed for path "m/5326/3600/0/0/0": ` +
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
		"xmss-leaves", "vrf-slots", "vrf-data-bytes", "max-parallel", "as-json-list",
	} {
		assert.Contains(t, flags, name)
	}

	assert.Len(t, flags, 12)
	assert.Equal(t, "32", flags["vrf-data-bytes"].def)
	assert.Equal(t, "validator", flags["role"].def)
}
