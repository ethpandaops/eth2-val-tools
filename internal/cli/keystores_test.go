package cli

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// keystoresTree lists the files and directories below root the way
// testdata/golden/keystores_tree.txt records them: "<mode> <d|f> <path>". Directory
// modes depend on the umask and are left out.
func keystoresTree(t *testing.T, root string) []string {
	t.Helper()

	var lines []string

	err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}

		if path == root {
			return nil
		}

		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}

		if entry.IsDir() {
			lines = append(lines, "d "+filepath.ToSlash(rel))

			return nil
		}

		info, err := entry.Info()
		if err != nil {
			return err
		}

		mode := "644"
		if runtime.GOOS != "windows" {
			mode = fmt.Sprintf("%o", info.Mode().Perm())
		}

		lines = append(lines, mode+" f "+filepath.ToSlash(rel))

		return nil
	})
	require.NoError(t, err)

	return lines
}

// goldenKeystoresTree is the tree the old tool wrote for accounts [0, 2) of the test
// mnemonic, without the directory modes.
func goldenKeystoresTree(t *testing.T) []string {
	t.Helper()

	var lines []string

	for _, line := range strings.Split(goldenFile(t, "keystores_tree.txt"), "\n") {
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}

		mode, rest, ok := strings.Cut(line, " ")
		require.True(t, ok, line)

		if strings.HasPrefix(rest, "d ") {
			lines = append(lines, rest)

			continue
		}

		lines = append(lines, mode+" "+rest)
	}

	require.NotEmpty(t, lines)

	return lines
}

func TestKeystoresCommand(t *testing.T) {
	outLoc := filepath.Join(t.TempDir(), "assigned_data")
	args := []string{
		"keystores", "--insecure",
		"--source-mnemonic", testMnemonic,
		"--source-min", "0", "--source-max", "2",
		"--prysm-pass", "test",
		"--out-loc", outLoc,
	}

	stdout, stderr, code := runCLI(t.Context(), args...)
	require.Equal(t, 0, code, stderr)
	assert.Empty(t, stdout)

	// The only output is the one log line of the writer, without any secret.
	assert.Equal(t, 1, strings.Count(stderr, "\n"), stderr)
	assert.Contains(t, stderr, "writing validator keystores")
	assert.Contains(t, stderr, "entries=2")
	assert.NotContains(t, stderr, "abandon")

	// Same files, with the same modes, as the old tool wrote for these arguments.
	assert.Equal(t, goldenKeystoresTree(t), keystoresTree(t, outLoc))

	pubkeysJSON, err := os.ReadFile(filepath.Join(outLoc, "pubkeys.json"))
	require.NoError(t, err)

	var pubkeys []string

	require.NoError(t, json.Unmarshal(pubkeysJSON, &pubkeys))
	// Accounts 0 and 1, in account order: the first two lines of the pubkeys command.
	assert.Equal(t, strings.Split(goldenFile(t, "pubkeys.stdout"), "\n")[:2], pubkeys)

	secret, err := os.ReadFile(filepath.Join(outLoc, "secrets", pubkeys[0]))
	require.NoError(t, err)
	assert.Len(t, secret, 44, "32 random bytes in base64")

	t.Run("a second run into the same directory fails", func(t *testing.T) {
		before := keystoresTree(t, outLoc)

		stdout, stderr, code := runCLI(t.Context(), args...)
		assert.Equal(t, 1, code)
		assert.Empty(t, stdout)
		assert.Equal(t,
			"failed to write output: output for assignments already exists! Aborting\n", stderr)

		assert.Equal(t, before, keystoresTree(t, outLoc))

		after, err := os.ReadFile(filepath.Join(outLoc, "secrets", pubkeys[0]))
		require.NoError(t, err)
		assert.Equal(t, secret, after, "the first run is left untouched")
	})
}

// TestKeystoresCommandPprof checks --pprof, which writes cpu.pprof to the current
// directory, and the default output directory, which is relative to it too.
func TestKeystoresCommandPprof(t *testing.T) {
	// Account 3 only. Read before the directory changes: the golden path is relative.
	pubkey := strings.Split(goldenFile(t, "pubkeys.stdout"), "\n")[3]

	dir := t.TempDir()
	t.Chdir(dir)

	stdout, stderr, code := runCLI(t.Context(),
		"keystores", "--insecure", "--pprof",
		"--source-mnemonic", testMnemonic,
		"--source-min", "3", "--source-max", "4",
	)
	require.Equal(t, 0, code, stderr)
	assert.Empty(t, stdout)

	profile, err := os.Stat(filepath.Join(dir, "cpu.pprof"))
	require.NoError(t, err)
	assert.False(t, profile.IsDir())

	keystore, err := os.ReadFile(
		filepath.Join(dir, "assigned_data", "keys", pubkey, "voting-keystore.json"))
	require.NoError(t, err)
	assert.Contains(t, string(keystore), `"pubkey":"`+strings.TrimPrefix(pubkey, "0x")+`"`)
	// --insecure selects two PBKDF2 iterations.
	assert.Contains(t, string(keystore), `"c":2,`)

	pubkeysJSON, err := os.ReadFile(filepath.Join(dir, "assigned_data", "pubkeys.json"))
	require.NoError(t, err)
	assert.JSONEq(t, `["`+pubkey+`"]`, string(pubkeysJSON))
}

func TestKeystoresCommandErrors(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "no mnemonic",
			args:   []string{"--source-max", "1"},
			stderr: "failed to assign validators: mnemonic is not valid\n",
		},
		{
			name:   "invalid mnemonic",
			args:   []string{"--source-mnemonic", "abandon abandon abandon", "--source-max", "1"},
			stderr: "failed to assign validators: mnemonic is not valid\n",
		},
		{
			name:   "max-parallel 0",
			args:   []string{"--source-mnemonic", testMnemonic, "--max-parallel", "0"},
			stderr: "invalid max-parallel 0\n",
		},
		{
			name:   "negative max-parallel",
			args:   []string{"--source-mnemonic", testMnemonic, "--max-parallel", "-2"},
			stderr: "invalid max-parallel -2\n",
		},
		{
			name: "reversed range",
			args: []string{
				"--source-mnemonic", testMnemonic, "--source-min", "2", "--source-max", "1",
			},
			stderr: "invalid range: source-max 1 is below source-min 2\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			outLoc := filepath.Join(t.TempDir(), "out")
			args := append([]string{"keystores", "--insecure", "--out-loc", outLoc}, c.args...)

			stdout, stderr, code := runCLI(t.Context(), args...)
			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr, stderr)
			assert.NoDirExists(t, outLoc, "nothing is written when the command fails")
		})
	}
}

func TestKeystoresCommandCancelled(t *testing.T) {
	outLoc := filepath.Join(t.TempDir(), "out")

	stdout, stderr, code := runCLI(cancelledContext(t),
		"keystores", "--insecure", "--source-mnemonic", testMnemonic,
		"--source-max", "4", "--out-loc", outLoc)
	assert.Equal(t, 1, code)
	assert.Empty(t, stdout)
	assert.Equal(t, "failed to assign validators: context canceled\n", stderr)
	assert.NoDirExists(t, outLoc)
}

func TestKeystoresCommandDefaults(t *testing.T) {
	flags := findCommand(t, "keystores").Flags()

	workers := defaultKeystoreWorkers()
	assert.GreaterOrEqual(t, workers, 1)
	assert.LessOrEqual(t, workers, 10)
	assert.LessOrEqual(t, workers, max(runtime.NumCPU()/2, 1))
	assert.Equal(t, strconv.Itoa(workers), flags.Lookup("max-parallel").DefValue)

	assert.Equal(t, "assigned_data", flags.Lookup("out-loc").DefValue)
	assert.Equal(t, "false", flags.Lookup("insecure").DefValue)
	assert.Equal(t, "false", flags.Lookup("pprof").DefValue)
	assert.Empty(t, flags.Lookup("prysm-pass").DefValue)
}
