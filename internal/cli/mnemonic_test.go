package cli

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
)

func TestMnemonicCommand(t *testing.T) {
	stdout, stderr, code := runCLI(t.Context(), "mnemonic")

	require.Equal(t, 0, code)
	assert.Empty(t, stderr)

	// The old tool printed the words without a trailing newline.
	assert.NotContains(t, stdout, "\n")
	assert.Equal(t, strings.TrimSpace(stdout), stdout)
	assert.Len(t, strings.Split(stdout, " "), 24)

	_, err := mnemonic.Seed(stdout, "")
	require.NoError(t, err, "the output is a valid mnemonic")

	second, _, code := runCLI(t.Context(), "mnemonic")
	require.Equal(t, 0, code)
	assert.NotEqual(t, stdout, second, "every run gives a new mnemonic")
}

func TestMnemonicCommandFlags(t *testing.T) {
	cmd := findCommand(t, "mnemonic")

	assert.Empty(t, localFlags(cmd))
	assert.Equal(t, "Create a random mnemonic", cmd.Short)

	stdout, stderr, code := runCLI(t.Context(), "mnemonic", "--source-min", "1")
	assert.Equal(t, 1, code)
	assert.Empty(t, stdout)
	assert.Equal(t, "unknown flag: --source-min\n", stderr)
}

// TestMnemonicCommandDoesNotLogTheMnemonic runs at the most verbose level.
func TestMnemonicCommandDoesNotLogTheMnemonic(t *testing.T) {
	stdout, stderr, code := runCLI(t.Context(), "--log-level", "trace", "mnemonic")

	require.Equal(t, 0, code)
	assert.Contains(t, stderr, "generating a mnemonic")

	for _, word := range strings.Split(stdout, " ") {
		// Short words also occur in the log line itself.
		if len(word) > 5 && word != "mnemonic" && word != "generating" && word != "entropy" {
			assert.NotContains(t, stderr, word)
		}
	}
}
