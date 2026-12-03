package cli

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPubkeysCommandRanges(t *testing.T) {
	golden := strings.SplitAfter(goldenFile(t, "pubkeys.stdout"), "\n")
	require.Len(t, golden, 5, "four lines and the empty rest")

	cases := []struct {
		name   string
		args   []string
		stdout string
	}{
		{name: "no range", stdout: ""},
		{name: "empty range", args: []string{"--source-min", "2", "--source-max", "2"}},
		{name: "first", args: []string{"--source-max", "1"}, stdout: golden[0]},
		{
			name:   "middle",
			args:   []string{"--source-min", "1", "--source-max", "3"},
			stdout: golden[1] + golden[2],
		},
		{
			name:   "last, one worker",
			args:   []string{"--source-min", "3", "--source-max", "4", "--max-parallel", "1"},
			stdout: golden[3],
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			args := append([]string{"pubkeys", "--validators-mnemonic", testMnemonic}, c.args...)

			stdout, stderr, code := runCLI(t.Context(), args...)
			assert.Equal(t, 0, code)
			assert.Equal(t, c.stdout, stdout)
			assert.Empty(t, stderr)
		})
	}
}

// TestPubkeysCommandTrimsMnemonic checks that whitespace around the mnemonic, as a
// file read by a shell leaves it, does not change the keys.
func TestPubkeysCommandTrimsMnemonic(t *testing.T) {
	stdout, stderr, code := runCLI(t.Context(),
		"pubkeys", "--validators-mnemonic", "\n  "+testMnemonic+" \n", "--source-max", "4")

	assert.Equal(t, 0, code)
	assert.Equal(t, goldenFile(t, "pubkeys.stdout"), stdout)
	assert.Empty(t, stderr)
}

// TestPubkeysCommandParallelOrder compares a range larger than the look-ahead window
// between one and many workers.
func TestPubkeysCommandParallelOrder(t *testing.T) {
	args := []string{
		"pubkeys", "--validators-mnemonic", testMnemonic,
		"--source-min", "100", "--source-max", "164",
	}

	sequential, stderr, code := runCLI(t.Context(), append(args, "--max-parallel", "1")...)
	require.Equal(t, 0, code, stderr)

	lines := strings.Split(strings.TrimSuffix(sequential, "\n"), "\n")
	require.Len(t, lines, 64)

	seen := make(map[string]struct{}, len(lines))

	for _, line := range lines {
		assert.Len(t, line, 2+96)
		assert.True(t, strings.HasPrefix(line, "0x"))

		seen[line] = struct{}{}
	}

	assert.Len(t, seen, 64, "every account has its own key")

	for _, parallel := range []string{"2", "3", "64"} {
		stdout, stderr, code := runCLI(t.Context(), append(args, "--max-parallel", parallel)...)
		require.Equal(t, 0, code, stderr)
		assert.Equal(t, sequential, stdout, "max-parallel %s", parallel)
	}
}

func TestPubkeysCommandErrors(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "no mnemonic",
			args:   []string{"--source-max", "4"},
			stderr: "bad validator mnemonic: mnemonic is not valid\n",
		},
		{
			name: "mnemonic with a bad checksum",
			args: []string{
				"--validators-mnemonic", strings.Replace(testMnemonic, "about", "abandon", 1),
			},
			stderr: "bad validator mnemonic: mnemonic is not valid\n",
		},
		{
			name:   "max-parallel 0",
			args:   []string{"--validators-mnemonic", testMnemonic, "--max-parallel", "0"},
			stderr: "invalid max-parallel 0\n",
		},
		{
			name:   "negative max-parallel",
			args:   []string{"--validators-mnemonic", testMnemonic, "--max-parallel", "-1"},
			stderr: "invalid max-parallel -1\n",
		},
		{
			name: "reversed range",
			args: []string{
				"--validators-mnemonic", testMnemonic, "--source-min", "9", "--source-max", "1",
			},
			stderr: "invalid range: source-max 1 is below source-min 9\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), append([]string{"pubkeys"}, c.args...)...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr, stderr)
		})
	}
}

func TestPubkeysCommandCancelled(t *testing.T) {
	stdout, stderr, code := runCLI(cancelledContext(t),
		"pubkeys", "--validators-mnemonic", testMnemonic, "--source-max", "4")

	assert.Equal(t, 1, code)
	assert.Empty(t, stdout)
	assert.Equal(t, "context canceled\n", stderr)
}
