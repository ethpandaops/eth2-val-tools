package cli

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/capella"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// blsAddressChangeArgs are the arguments of a valid bls-address-change run.
func blsAddressChangeArgs(extra ...string) []string {
	return append([]string{
		"bls-address-change",
		"--withdrawals-mnemonic", testMnemonic,
		"--fork-version", testForkVersion,
		"--genesis-validators-root", testGenesisRoot,
		"--execution-address", goldenAddressOld,
	}, extra...)
}

func TestBLSAddressChangeCommandEmptyRange(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stdout string
	}{
		{name: "lines, no range", stdout: ""},
		{name: "lines, empty range", args: []string{"--source-min", "9", "--source-max", "9"}},
		{name: "list, no range", args: []string{"--as-json-list"}, stdout: "[\n]\n"},
		{
			name:   "list, empty range",
			args:   []string{"--as-json-list", "--source-min", "9", "--source-max", "9"},
			stdout: "[\n]\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), blsAddressChangeArgs(c.args...)...)

			assert.Equal(t, 0, code)
			assert.Equal(t, c.stdout, stdout)
			assert.Empty(t, stderr)
		})
	}
}

// TestBLSAddressChangeCommandRange checks a range that does not start at zero: the
// account index is the validator index, and the address is printed with its EIP-55
// checksum however it was given.
func TestBLSAddressChangeCommandRange(t *testing.T) {
	golden := strings.SplitAfter(
		strings.ReplaceAll(goldenFile(t, "bls_address_change.stdout"),
			goldenAddressOld, goldenAddressNew), "\n")
	require.Len(t, golden, 4, "three lines and the empty rest")

	stdout, stderr, code := runCLI(t.Context(),
		blsAddressChangeArgs("--source-min", "1", "--source-max", "3")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, golden[1]+golden[2], stdout)

	stdout, stderr, code = runCLI(t.Context(),
		blsAddressChangeArgs("--source-min", "2", "--source-max", "3", "--as-json-list")...)
	require.Equal(t, 0, code, stderr)
	assert.Equal(t, "[\n"+golden[2]+"]\n", stdout)
	assert.NotContains(t, stdout, goldenAddressOld)

	var list []*capella.SignedBLSToExecutionChange

	require.NoError(t, json.Unmarshal([]byte(stdout), &list))
	require.Len(t, list, 1)
	assert.Equal(t, uint64(2), uint64(list[0].Message.ValidatorIndex))
	assert.Equal(t, goldenAddressNew, list[0].Message.ToExecutionAddress.String())
}

func TestBLSAddressChangeCommandErrors(t *testing.T) {
	const (
		mnemonicFlag = "--withdrawals-mnemonic"
		forkFlag     = "--fork-version"
		rootFlag     = "--genesis-validators-root"
		addressFlag  = "--execution-address"
	)

	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name: "no fork version",
			args: []string{
				mnemonicFlag, testMnemonic, rootFlag, testGenesisRoot, addressFlag, goldenAddressOld,
			},
			stderr: `cannot decode fork version: expected 4 bytes of hex, got ""`,
		},
		{
			name: "no execution address",
			args: []string{
				mnemonicFlag, testMnemonic, forkFlag, testForkVersion, rootFlag, testGenesisRoot,
			},
			stderr: `cannot decode execution addr: expected 20 bytes of hex, got ""`,
		},
		{
			name: "root as execution address",
			args: []string{
				mnemonicFlag, testMnemonic, forkFlag, testForkVersion, rootFlag, testGenesisRoot,
				addressFlag, testGenesisRoot,
			},
			stderr: `cannot decode execution addr: expected 20 bytes of hex, got "` +
				testGenesisRoot + `"`,
		},
		{
			name: "no genesis validators root",
			args: []string{
				mnemonicFlag, testMnemonic, forkFlag, testForkVersion, addressFlag, goldenAddressOld,
			},
			stderr: `cannot decode genesis validators root: expected 32 bytes of hex, got ""`,
		},
		{
			name: "no mnemonic",
			args: []string{
				forkFlag, testForkVersion, rootFlag, testGenesisRoot, addressFlag, goldenAddressOld,
			},
			stderr: "bad withdrawal mnemonic: mnemonic is not valid",
		},
		{
			name: "max-parallel 0",
			args: []string{
				mnemonicFlag, testMnemonic, forkFlag, testForkVersion, rootFlag, testGenesisRoot,
				addressFlag, goldenAddressOld, "--max-parallel", "0",
			},
			stderr: "invalid max-parallel 0",
		},
		{
			name: "reversed range",
			args: []string{
				mnemonicFlag, testMnemonic, forkFlag, testForkVersion, rootFlag, testGenesisRoot,
				addressFlag, goldenAddressOld, "--source-min", "7",
			},
			stderr: "invalid range: source-max 2 is below source-min 7",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{"bls-address-change", "--source-max", "2", "--as-json-list"},
				c.args...)

			stdout, stderr, code := runCLI(t.Context(), args...)
			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr+"\n", stderr)
		})
	}
}

func TestBLSAddressChangeCommandCancelled(t *testing.T) {
	stdout, stderr, code := runCLI(cancelledContext(t),
		blsAddressChangeArgs("--source-max", "4", "--as-json-list")...)

	assert.Equal(t, 1, code)
	assert.Empty(t, stdout)
	assert.Equal(t, "context canceled\n", stderr)
}
