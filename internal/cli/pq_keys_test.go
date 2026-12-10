package cli

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// testChainID is the --chain-id of the pq-keys and pq-registration tests.
	testChainID = 560048
	// The ranges of the pq-keys and pq-registration tests, and the sizes of the leanXMSS
	// tree cache and of the VRF cache over them.
	testXMSSLeaves    = "0:15"
	testVRFSlots      = "0:31"
	testXMSSCacheSize = 26
	testVRFCacheSize  = 152
)

// pqKeysArgs are the arguments of a pq-keys run that writes keys over small ranges to out.
func pqKeysArgs(out string, extra ...string) []string {
	return append([]string{
		"pq-keys", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID),
		"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots, "--out-loc", out,
	}, extra...)
}

// pqKeysBase is the path without extension of the key files of the test mnemonic.
func pqKeysBase(t *testing.T, out string, role erc8517.Role) string {
	t.Helper()

	seed, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	return filepath.Join(out, keygen.FileBase(seed, testChainID, role))
}

func requireFile(t *testing.T, path string) []byte {
	t.Helper()

	data, err := os.ReadFile(path)
	require.NoError(t, err)

	return data
}

func requireLeanXMSS(t *testing.T) {
	t.Helper()

	if !xmss.Supported {
		t.Skip("this build has no leanXMSS support")
	}
}

func TestPQKeysCommand(t *testing.T) {
	requireLeanXMSS(t)

	out := filepath.Join(t.TempDir(), "out")
	base := pqKeysBase(t, out, erc8517.RoleValidator)
	stateSize := leanvrf.RootSize + testVRFCacheSize

	stdout, stderr, code := runCLI(t.Context(), pqKeysArgs(out, "--source-max", "2")...)
	require.Equal(t, 0, code, stderr)

	assert.Equal(t, base+".bin\n", stdout)
	assert.Contains(t, stderr, `msg="leanXMSS public key 2/2"`)
	assert.Contains(t, stderr, `msg="VRF key 2/2"`)
	assert.Contains(t, stderr, "command=pq-keys")
	assert.NotContains(t, stderr, "abandon", "the mnemonic is not logged")
	assert.NotContains(t, stderr, "full range")

	keys := requireFile(t, base+".bin")
	states := requireFile(t, base+".vrf")

	require.Len(t, keys, 2*keygen.KeyRecordSize)
	require.Len(t, states, 2*stateSize)
	assert.Len(t, requireFile(t, base+".xmss"), 2*testXMSSCacheSize)
	assert.JSONEq(t, `{"xmss_leaves":"0:15","vrf_slots":"0:31"}`, string(requireFile(t, base+".json")))

	for account := range 2 {
		record := keys[account*keygen.KeyRecordSize:][:keygen.KeyRecordSize]

		assert.NotEqual(t, make([]byte, 36), record[:36], "public key of account %d", account)
		assert.Equal(t, states[account*stateSize:][:36], record[36:], "VRF root of account %d", account)
		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(record[:36]), "voting-keystore.json"))
		assert.FileExists(t, filepath.Join(out, "secrets", "0x"+hex.EncodeToString(record[:36])))
	}

	t.Run("resume with one more account", func(t *testing.T) {
		stdout, stderr, code := runCLI(t.Context(), pqKeysArgs(out, "--source-max", "3")...)
		require.Equal(t, 0, code, stderr)
		assert.Equal(t, base+".bin\n", stdout)

		after := requireFile(t, base+".bin")
		require.Len(t, after, 3*keygen.KeyRecordSize)
		assert.Equal(t, keys, after[:2*keygen.KeyRecordSize])
	})

	t.Run("other ranges", func(t *testing.T) {
		for _, extra := range [][]string{
			{"--xmss-leaves", "0:31"}, {"--vrf-slots", "0:15"}, {"--vrf=false"},
		} {
			stdout, stderr, code := runCLI(t.Context(),
				append(pqKeysArgs(out, "--source-max", "2"), extra...)...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Contains(t, stderr, "keys over other ranges are other keys, use another output directory")
		}
	})

	t.Run("other leaves are other keys", func(t *testing.T) {
		other := filepath.Join(t.TempDir(), "out")

		_, stderr, code := runCLI(t.Context(), pqKeysArgs(other, "--source-max", "1",
			"--xmss-leaves", "0:31", "--keystores=false", "--xmss-cache=false")...)
		require.Equal(t, 0, code, stderr)

		otherKeys := requireFile(t, pqKeysBase(t, other, erc8517.RoleValidator)+".bin")
		assert.NotEqual(t, keys[:36], otherKeys[:36])
		assert.Equal(t, keys[36:72], otherKeys[36:72], "the VRF slots are the same")
		assert.NoDirExists(t, filepath.Join(other, "keys"))
		assert.NoFileExists(t, pqKeysBase(t, other, erc8517.RoleValidator)+".xmss")
	})
}

// TestPQKeysCommandWithoutVRF checks that accounts without a VRF key need no VRF slots.
func TestPQKeysCommandWithoutVRF(t *testing.T) {
	requireLeanXMSS(t)

	cases := []struct {
		name   string
		role   erc8517.Role
		extra  []string
		params string
	}{
		{name: "validators without VRF keys", role: erc8517.RoleValidator, extra: []string{"--vrf=false"}},
		{name: "builders", role: erc8517.RoleBuilder, extra: []string{"--role", "builder"}},
		{
			name: "builders ignore the VRF slots", role: erc8517.RoleBuilder,
			extra: []string{"--role", "builder", "--vrf-slots", "nonsense"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out")
			base := pqKeysBase(t, out, c.role)

			args := append([]string{
				"pq-keys", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID),
				"--xmss-leaves", testXMSSLeaves, "--out-loc", out, "--source-max", "1",
				"--keystores=false",
			}, c.extra...)

			stdout, stderr, code := runCLI(t.Context(), args...)
			require.Equal(t, 0, code, stderr)
			assert.Equal(t, base+".bin\n", stdout)
			assert.NotContains(t, stderr, "VRF key")

			keys := requireFile(t, base+".bin")
			require.Len(t, keys, keygen.KeyRecordSize)
			assert.NotEqual(t, make([]byte, 36), keys[:36])
			assert.Equal(t, make([]byte, 36), keys[36:])
			assert.NoFileExists(t, base+".vrf")

			var params keygen.Params

			require.NoError(t, json.Unmarshal(requireFile(t, base+".json"), &params))
			assert.Equal(t, keygen.Params{XMSSLeaves: testXMSSLeaves}, params)
		})
	}
}

func TestPQKeysCommandCancelled(t *testing.T) {
	requireLeanXMSS(t)

	out := filepath.Join(t.TempDir(), "out")

	stdout, _, code := runCLI(cancelledContext(t), pqKeysArgs(out, "--source-max", "1")...)

	assert.NotEqual(t, 0, code)
	assert.Empty(t, stdout)
	assert.NoDirExists(t, out)
}

func TestPQKeysCommandUnsupported(t *testing.T) {
	if xmss.Supported {
		t.Skip("this build has leanXMSS support")
	}

	out := filepath.Join(t.TempDir(), "out")

	for _, extra := range [][]string{nil, {"--role", "builder"}} {
		stdout, stderr, code := runCLI(t.Context(),
			append(pqKeysArgs(out, "--source-max", "1"), extra...)...)

		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t, xmss.ErrUnsupported.Error()+"\n", stderr)
	}

	assert.NoDirExists(t, out)
}

// TestPQKeysCommandErrors covers the flags that are rejected before any work.
func TestPQKeysCommandErrors(t *testing.T) {
	valid := func(extra ...string) []string {
		return append([]string{
			"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
			"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots,
		}, extra...)
	}

	cases := []struct {
		name string
		args []string
		// needsXMSS marks the flags the generator rejects, which a build without
		// leanXMSS does not get to.
		needsXMSS bool
		stderr    string
	}{
		{
			name:   "no chain ID and no leaves",
			args:   []string{"--mnemonic", testMnemonic, "--source-max", "1"},
			stderr: `required flag(s) "chain-id", "xmss-leaves" not set`,
		},
		{
			name: "no leaves",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
				"--vrf-slots", testVRFSlots,
			},
			stderr: `required flag(s) "xmss-leaves" not set`,
		},
		{
			name:   "unknown role",
			args:   valid("--role", "proposer"),
			stderr: `bad role: unknown role "proposer", expected validator or builder`,
		},
		{
			name:   "no worker",
			args:   valid("--max-parallel", "0"),
			stderr: "invalid max-parallel 0",
		},
		{
			name:   "reversed range",
			args:   valid("--source-min", "2"),
			stderr: "invalid range: source-max 1 is below source-min 2",
		},
		{
			name:   "leaves that are no range",
			args:   valid("--xmss-leaves", "16"),
			stderr: `bad --xmss-leaves: bad range "16": want first:last or full`,
		},
		{
			name:   "reversed leaves",
			args:   valid("--xmss-leaves", "9:3"),
			stderr: `bad --xmss-leaves: bad range "9:3": the last index is before the first`,
		},
		{
			name:   "reversed slots",
			args:   valid("--vrf-slots", "9:3"),
			stderr: `bad --vrf-slots: bad range "9:3": the last index is before the first`,
		},
		{
			name: "validators without slots",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
				"--xmss-leaves", testXMSSLeaves,
			},
			stderr: "--vrf-slots is not set: validators have a VRF key, give its slots or pass --vrf=false",
		},
		{
			name: "no mnemonic",
			args: []string{
				"--chain-id", "1", "--source-max", "1", "--xmss-leaves", testXMSSLeaves,
				"--vrf-slots", testVRFSlots,
			},
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name: "empty range",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1", "--xmss-leaves", testXMSSLeaves,
				"--vrf-slots", testVRFSlots,
			},
			needsXMSS: true,
			stderr:    "empty account range [0, 0)",
		},
		{
			name: "chain ID 0",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "0", "--source-max", "1",
				"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots,
			},
			needsXMSS: true,
			stderr:    "chain ID 0 out of range [1, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.needsXMSS {
				requireLeanXMSS(t)
			}

			out := filepath.Join(t.TempDir(), "out")

			stdout, stderr, code := runCLI(t.Context(),
				append([]string{"pq-keys", "--out-loc", out}, c.args...)...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr+"\n", stderr)
			assert.NoDirExists(t, out)
		})
	}
}

func TestPQKeysFlags(t *testing.T) {
	cmd := findCommand(t, "pq-keys")

	assert.Equal(t, "pq-keys", cmd.Use)
	assert.Equal(t, "Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, "+
		"leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range of "+
		"leanXMSS leaves and a range of VRF slots.", cmd.Short)

	assert.Equal(t, map[string]flagSpec{
		"mnemonic":   {"", "Mnemonic to derive the post-quantum seeds from."},
		"passphrase": {"", "Optional BIP-39 passphrase of the mnemonic."},
		"chain-id": {
			"0",
			"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 " +
				"for mainnet.",
		},
		"role": {
			"validator", "Role of the accounts: validator or builder. Builders have no VRF key.",
		},
		"source-min": {"0", "Minimum account index in HD path range (incl.)"},
		"source-max": {"0", "Maximum account index in HD path range (excl.)"},
		"out-loc": {
			"assigned_data",
			"Path of the output data: the key files, and the keys and secrets dirs of the " +
				"keystores. An existing output is completed, not overwritten.",
		},
		"xmss-leaves": {"", xmssLeavesUsage},
		"vrf": {
			"true",
			"Build the VRF key of every validator, for its VRF root and its VRF cache. " +
				"Disable to only get public keys and keystores.",
		},
		"vrf-slots": {"", vrfSlotsUsage},
		"keystores": {"true", "Write an ERC-8519 keystore and its password for every account."},
		"xmss-cache": {
			"true",
			"Write the leanXMSS tree cache of every account, which a validator client loads " +
				"instead of building the key.",
		},
		"max-parallel": {
			strconv.Itoa(runtime.NumCPU()),
			"Configure maximum number of worker routines deriving public keys.",
		},
	}, localFlags(cmd))
}
