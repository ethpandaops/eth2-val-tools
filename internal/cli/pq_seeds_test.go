package cli

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// pqSeedsArgs are the arguments of a valid pq-seeds run on chain 560048.
func pqSeedsArgs(extra ...string) []string {
	return append([]string{
		"pq-seeds", "--mnemonic", testMnemonic, "--chain-id", "560048",
	}, extra...)
}

func TestPQSeedsCommandEmptyRange(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stdout string
	}{
		{name: "lines, no range", stdout: ""},
		{name: "lines, empty range", args: []string{"--source-min", "4", "--source-max", "4"}},
		{name: "list, no range", args: []string{"--as-json-list"}, stdout: "[\n]\n"},
		{
			name:   "list, empty range",
			args:   []string{"--as-json-list", "--source-min", "4", "--source-max", "4"},
			stdout: "[\n]\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), pqSeedsArgs(c.args...)...)

			assert.Equal(t, 0, code)
			assert.Equal(t, c.stdout, stdout)
			assert.Empty(t, stderr)
		})
	}
}

// TestPQSeedsCommandRange checks a range that does not start at zero, the default role
// and the output fields of both roles.
func TestPQSeedsCommandRange(t *testing.T) {
	golden := strings.SplitAfter(goldenFile(t, "pq_seeds_validator.stdout"), "\n")
	require.Len(t, golden, 4, "three lines and the empty rest")

	// The default role is validator.
	stdout, stderr, code := runCLI(t.Context(),
		pqSeedsArgs("--source-min", "1", "--source-max", "3")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, golden[1]+golden[2], stdout)

	stdout, stderr, code = runCLI(t.Context(),
		pqSeedsArgs("--source-min", "2", "--source-max", "3", "--as-json-list")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, "[\n"+golden[2]+"]\n", stdout)

	var validators []map[string]string

	require.NoError(t, json.Unmarshal([]byte(stdout), &validators))
	require.Len(t, validators, 1)
	assert.Equal(t, "m/5326/3600/560048/0/2/0", validators[0]["path"])
	assert.Len(t, validators[0], 4)

	for _, field := range []string{"account_seed", "xmss_seed", "vrf_seed"} {
		assert.Len(t, validators[0][field], 2+64, field)
		assert.True(t, strings.HasPrefix(validators[0][field], "0x"), field)
	}

	stdout, stderr, code = runCLI(t.Context(),
		pqSeedsArgs("--role", "builder", "--source-max", "1", "--as-json-list")...)
	require.Equal(t, 0, code, stderr)

	var builders []map[string]string

	require.NoError(t, json.Unmarshal([]byte(stdout), &builders))
	require.Len(t, builders, 1)
	assert.Equal(t, "m/5326/3600/560048/1/0/0", builders[0]["path"])
	assert.NotContains(t, builders[0], "vrf_seed", "builders have no VRF seed")
	assert.Len(t, builders[0], 3)
}

func TestPQSeedsCommandErrors(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "generation outside hardened range",
			args:   []string{"--mnemonic", testMnemonic, "--chain-id", "1", "--generation", "2147483648"},
			stderr: "generation 2147483648 out of range [0, 2147483648)",
		},
		{
			name:   "no chain ID",
			args:   []string{"--mnemonic", testMnemonic, "--source-max", "2"},
			stderr: `required flag(s) "chain-id" not set`,
		},
		{
			name: "unknown role",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1", "--role", "proposer",
			},
			stderr: `bad role: unknown role "proposer", expected validator or builder`,
		},
		{
			name:   "role in upper case",
			args:   []string{"--mnemonic", testMnemonic, "--chain-id", "1", "--role", "Builder"},
			stderr: `bad role: unknown role "Builder", expected validator or builder`,
		},
		{
			name:   "no mnemonic",
			args:   []string{"--chain-id", "1", "--source-max", "2"},
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name:   "invalid mnemonic",
			args:   []string{"--mnemonic", "abandon abandon", "--chain-id", "1"},
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name: "chain ID 0",
			args: []string{"--mnemonic", testMnemonic, "--chain-id", "0", "--source-max", "2"},
			stderr: `failed to derive account seed for path "m/5326/3600/0/0/0/0": ` +
				"chain ID 0 out of range [1, 2147483648)",
		},
		{
			name: "chain ID 2^31",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "2147483648", "--source-max", "2",
			},
			stderr: `failed to derive account seed for path "m/5326/3600/2147483648/0/0/0": ` +
				"chain ID 2147483648 out of range [1, 2147483648)",
		},
		{
			name: "account 2^31",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1",
				"--source-min", "2147483648", "--source-max", "2147483649",
			},
			stderr: `failed to derive account seed for path "m/5326/3600/1/0/2147483648/0": ` +
				"index 2147483648 out of range [0, 2147483648)",
		},
		{
			name: "reversed range",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1",
				"--source-min", "2", "--source-max", "1",
			},
			stderr: "invalid range: source-max 1 is below source-min 2",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{"pq-seeds", "--as-json-list"}, c.args...)

			stdout, stderr, code := runCLI(t.Context(), args...)
			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr+"\n", stderr)
		})
	}
}

// TestPQSeedsCommandStopsAtTheLastAccount checks that the accounts below 2^31 are
// printed before the first one that cannot be derived fails the command.
func TestPQSeedsCommandStopsAtTheLastAccount(t *testing.T) {
	stdout, stderr, code := runCLI(t.Context(),
		pqSeedsArgs("--source-min", "2147483647", "--source-max", "2147483649")...)

	assert.Equal(t, 1, code)
	assert.Equal(t, 1, strings.Count(stdout, "\n"))
	assert.Contains(t, stdout, `{"path":"m/5326/3600/560048/0/2147483647/0",`)
	assert.Contains(t, stderr, `for path "m/5326/3600/560048/0/2147483648/0"`)
}

func TestPQSeedsCommandCancelled(t *testing.T) {
	for _, args := range [][]string{
		pqSeedsArgs("--source-max", "4"),
		pqSeedsArgs("--source-max", "4", "--as-json-list"),
		pqSeedsArgs("--as-json-list"),
	} {
		stdout, stderr, code := runCLI(cancelledContext(t), args...)

		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t, "context canceled\n", stderr)
	}
}

func TestPQSeedsCommandFlags(t *testing.T) {
	flags := findCommand(t, "pq-seeds").Flags()

	assert.Equal(t, "validator", flags.Lookup("role").DefValue)
	assert.Equal(t, "0", flags.Lookup("chain-id").DefValue)
	assert.Nil(t, flags.Lookup("max-parallel"), "seeds are derived one after the other")
}

func TestPQSeedsNormalizesPassphrase(t *testing.T) {
	args := pqSeedsArgs("--source-max", "1", "--passphrase")
	first, stderr, code := runCLI(t.Context(), append(args, "caf\u00e9")...)
	require.Equal(t, 0, code, stderr)
	second, stderr, code := runCLI(t.Context(), append(args, "cafe\u0301")...)
	require.Equal(t, 0, code, stderr)
	require.Equal(t, first, second)
}
