package cli

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/deposit"
)

// depositDataArgs are the arguments of a deposit-data run with BLS credentials.
func depositDataArgs(extra ...string) []string {
	return append([]string{
		"deposit-data",
		"--validators-mnemonic", testMnemonic,
		"--withdrawals-mnemonic", testMnemonic,
		"--fork-version", testForkVersion,
	}, extra...)
}

func TestDepositDataCommandEmptyRange(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stdout string
	}{
		{name: "lines, no range", stdout: ""},
		{name: "lines, empty range", args: []string{"--source-min", "5", "--source-max", "5"}},
		{name: "list, no range", args: []string{"--as-json-list"}, stdout: "[\n]\n"},
		{
			name:   "list, empty range",
			args:   []string{"--as-json-list", "--source-min", "5", "--source-max", "5"},
			stdout: "[\n]\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), depositDataArgs(c.args...)...)

			assert.Equal(t, 0, code)
			assert.Equal(t, c.stdout, stdout)
			assert.Empty(t, stderr)
		})
	}
}

// TestDepositDataCommandRange checks that a range that does not start at zero gives the
// lines of exactly those accounts, and that a list of one has no comma.
func TestDepositDataCommandRange(t *testing.T) {
	golden := strings.SplitAfter(goldenFile(t, "deposit_data_0x00.stdout"), "\n")
	require.Len(t, golden, 4, "three lines and the empty rest")

	stdout, stderr, code := runCLI(t.Context(),
		depositDataArgs("--source-min", "1", "--source-max", "3")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, golden[1]+golden[2], stdout)

	stdout, stderr, code = runCLI(t.Context(),
		depositDataArgs("--source-min", "2", "--source-max", "3", "--as-json-list")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, "[\n"+golden[2]+"]\n", stdout)

	var list []deposit.Data

	require.NoError(t, json.Unmarshal([]byte(stdout), &list))
	require.Len(t, list, 1)
	assert.Equal(t, "m/12381/3600/2/0/0", list[0].Account)
	assert.Equal(t, deposit.DefaultAmountGwei, list[0].Value)
}

// TestDepositDataCommandParallelOrder compares a range larger than the look-ahead
// window between one and many workers.
func TestDepositDataCommandParallelOrder(t *testing.T) {
	if testing.Short() {
		t.Skip("signs 48 deposits twice")
	}

	args := depositDataArgs("--source-min", "0", "--source-max", "48",
		"--withdrawal-credentials-type", "0x01",
		"--withdrawal-address", goldenAddressNew, "--as-json-list")

	sequential, stderr, code := runCLI(t.Context(), append(args, "--max-parallel", "1")...)
	require.Equal(t, 0, code, stderr)

	parallel, stderr, code := runCLI(t.Context(), append(args, "--max-parallel", "3")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, sequential, parallel)

	var list []deposit.Data

	require.NoError(t, json.Unmarshal([]byte(parallel), &list))
	require.Len(t, list, 48)
	assert.Equal(t, "m/12381/3600/47/0/0", list[47].Account)
}

func TestDepositDataCommandErrors(t *testing.T) {
	validators := []string{"--validators-mnemonic", testMnemonic}
	fork := []string{"--fork-version", testForkVersion}

	cases := []struct {
		name   string
		args   [][]string
		stderr string
	}{
		{
			name:   "no fork version",
			args:   [][]string{validators},
			stderr: `cannot decode fork version: expected 4 bytes of hex, got ""`,
		},
		{
			name:   "short fork version",
			args:   [][]string{validators, {"--fork-version", "0x1234"}},
			stderr: `cannot decode fork version: expected 4 bytes of hex, got "0x1234"`,
		},
		{
			name:   "no validator mnemonic",
			args:   [][]string{fork},
			stderr: "bad validator mnemonic: mnemonic is not valid",
		},
		{
			name:   "invalid validator mnemonic",
			args:   [][]string{fork, {"--validators-mnemonic", "abandon abandon"}},
			stderr: "bad validator mnemonic: mnemonic is not valid",
		},
		{
			name:   "0x00 without a withdrawals mnemonic",
			args:   [][]string{validators, fork},
			stderr: "withdrawals-mnemonic is required for 0x00 withdrawal credentials",
		},
		{
			name: "0x00 with an address instead of a mnemonic",
			args: [][]string{
				validators, fork, {"--withdrawal-address", goldenAddressNew},
			},
			stderr: "withdrawals-mnemonic is required for 0x00 withdrawal credentials",
		},
		{
			name:   "invalid withdrawals mnemonic",
			args:   [][]string{validators, fork, {"--withdrawals-mnemonic", "abandon"}},
			stderr: "bad withdrawal mnemonic: mnemonic is not valid",
		},
		{
			name: "0x01 without an address",
			args: [][]string{
				validators, fork, {"--withdrawal-credentials-type", "0x01"},
			},
			stderr: "withdrawal-address is required when using 0x01 withdrawal credentials",
		},
		{
			name: "0x02 without an address",
			args: [][]string{
				validators, fork, {"--withdrawal-credentials-type", "0x02"},
			},
			stderr: "withdrawal-address is required when using 0x02 withdrawal credentials",
		},
		{
			name: "0xb0 with a mnemonic instead of an address",
			args: [][]string{
				validators, fork,
				{"--withdrawal-credentials-type", "0xb0", "--withdrawals-mnemonic", testMnemonic},
			},
			stderr: "withdrawal-address is required when using 0xb0 withdrawal credentials",
		},
		{
			name: "short address",
			args: [][]string{
				validators, fork,
				{"--withdrawal-credentials-type", "0x01", "--withdrawal-address", "0x742d"},
			},
			stderr: `cannot decode withdrawal address: expected 20 bytes of hex, got "0x742d"`,
		},
		{
			name: "unknown credentials type",
			args: [][]string{
				validators, fork,
				{"--withdrawal-credentials-type", "0x03", "--withdrawal-address", goldenAddressNew},
			},
			stderr: "invalid withdrawal credential type: 0x03 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			name: "credentials type in upper case",
			args: [][]string{
				validators, fork,
				{"--withdrawal-credentials-type", "0xB0", "--withdrawal-address", goldenAddressNew},
			},
			stderr: "invalid withdrawal credential type: 0xB0 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			name: "max-parallel 0",
			args: [][]string{
				validators, fork, {"--withdrawals-mnemonic", testMnemonic, "--max-parallel", "0"},
			},
			stderr: "invalid max-parallel 0",
		},
		{
			name: "reversed range",
			args: [][]string{
				validators, fork,
				{"--withdrawals-mnemonic", testMnemonic, "--source-min", "3", "--source-max", "2"},
			},
			stderr: "invalid range: source-max 2 is below source-min 3",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// A non-empty range and list mode: a failed validation still prints nothing
			// to stdout, not even the opening bracket.
			args := []string{"deposit-data", "--source-max", "2", "--as-json-list"}
			for _, part := range c.args {
				args = append(args, part...)
			}

			stdout, stderr, code := runCLI(t.Context(), args...)
			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr+"\n", stderr)
		})
	}
}

func TestDepositDataCommandCancelled(t *testing.T) {
	for _, list := range []bool{false, true} {
		args := depositDataArgs("--source-max", "4")
		if list {
			args = append(args, "--as-json-list")
		}

		stdout, stderr, code := runCLI(cancelledContext(t), args...)
		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t, "context canceled\n", stderr)
	}
}

func TestDepositDataCommandDefaults(t *testing.T) {
	flags := findCommand(t, "deposit-data").Flags()

	assert.Equal(t, "0x00", flags.Lookup("withdrawal-credentials-type").DefValue)
	assert.Equal(t, "32000000000", flags.Lookup("amount").DefValue)
	assert.Equal(t, "false", flags.Lookup("as-json-list").DefValue)
	assert.Equal(t, "0", flags.Lookup("source-min").DefValue)
	assert.Equal(t, "0", flags.Lookup("source-max").DefValue)
}
