package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	goldenDir    = "internal/cli/testdata/golden"
	testMnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon about"
)

// buildBinary builds the tool into a temporary directory and returns its path.
func buildBinary(t *testing.T) string {
	t.Helper()

	goTool, err := exec.LookPath("go")
	if err != nil {
		t.Skip("the go tool is needed to build the binary")
	}

	name := "eth2-val-tools"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}

	binary := filepath.Join(t.TempDir(), name)

	build := exec.CommandContext(t.Context(), goTool, "build", "-o", binary, ".")

	output, err := build.CombinedOutput()
	require.NoError(t, err, string(output))

	return binary
}

// runBinary runs the built tool and returns its output and its exit code.
func runBinary(t *testing.T, binary string, args ...string) (stdout, stderr string, code int) {
	t.Helper()

	var outBuf, errBuf bytes.Buffer

	cmd := exec.CommandContext(t.Context(), binary, args...)
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf

	err := cmd.Run()

	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return outBuf.String(), errBuf.String(), exitErr.ExitCode()
	}

	require.NoError(t, err)

	return outBuf.String(), errBuf.String(), 0
}

func goldenFile(t *testing.T, name string) string {
	t.Helper()

	data, err := os.ReadFile(filepath.Join(goldenDir, name))
	require.NoError(t, err)

	return string(data)
}

// TestBinary runs the real binary: main wires the arguments, both streams and the exit
// code of the process to the CLI.
func TestBinary(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the binary")
	}

	binary := buildBinary(t)

	t.Run("pubkeys", func(t *testing.T) {
		stdout, stderr, code := runBinary(t, binary,
			"pubkeys", "--validators-mnemonic", testMnemonic,
			"--source-min", "0", "--source-max", "4")

		assert.Equal(t, 0, code)
		assert.Equal(t, goldenFile(t, "pubkeys.stdout"), stdout)
		assert.Empty(t, stderr)
	})

	t.Run("invalid mnemonic", func(t *testing.T) {
		stdout, stderr, code := runBinary(t, binary,
			"pubkeys", "--validators-mnemonic", "abandon abandon abandon",
			"--source-min", "0", "--source-max", "4")

		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t, goldenFile(t, "error_invalid_mnemonic.stderr"), stderr)
	})

	t.Run("bare invocation prints the help", func(t *testing.T) {
		stdout, stderr, code := runBinary(t, binary)

		assert.Equal(t, 0, code)
		assert.Contains(t, stdout, "Usage:\n  eth2-val-tools [flags]\n")
		assert.Empty(t, stderr)
	})

	t.Run("unknown command", func(t *testing.T) {
		stdout, stderr, code := runBinary(t, binary, "no-such-command")

		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t, "unknown command \"no-such-command\" for \"eth2-val-tools\"\n", stderr)
	})
}
