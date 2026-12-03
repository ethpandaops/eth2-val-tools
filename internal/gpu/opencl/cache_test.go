//go:build (linux || windows || darwin) && (amd64 || arm64)

package opencl

import (
	"bytes"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCacheKey(t *testing.T) {
	sources := []string{"platform", "vrf", "entry"}
	key := func(inputs [6]string, sources []string) string {
		return cacheKey(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], sources)
	}
	base := [6]string{"NVIDIA CUDA", "RTX 3090", "NVIDIA Corporation", "595.112", "OpenCL 3.0",
		"-cl-std=CL1.2"}
	want := key(base, sources)

	require.Len(t, want, 64)
	require.Regexp(t, `^[0-9a-f]{64}$`, want)
	require.Equal(t, want, key(base, []string{"platform", "vrf", "entry"}), "stable")

	for i, name := range []string{
		"platform", "device", "vendor", "driver version", "device version", "options",
	} {
		t.Run(name, func(t *testing.T) {
			changed := base
			changed[i] += "x"

			require.NotEqual(t, want, key(changed, sources))
		})
	}

	tests := []struct {
		name    string
		inputs  [6]string
		sources []string
	}{
		{"source changed", base, []string{"platform", "vrf", "entry "}},
		{"source order", base, []string{"vrf", "platform", "entry"}},
		{"source boundary", base, []string{"platformv", "rf", "entry"}},
		{"sources joined", base, []string{"platformvrf", "entry"}},
		{"source added", base, []string{"platform", "vrf", "entry", ""}},
		{"no sources", base, nil},
		{"field boundary", [6]string{"NVIDIA CUDAR", "TX 3090", base[2], base[3], base[4],
			base[5]}, sources},
		{"options into sources", [6]string{base[0], base[1], base[2], base[3], base[4], ""},
			[]string{"-cl-std=CL1.2", "platform", "vrf", "entry"}},
	}

	seen := map[string]string{want: "base"}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := key(test.inputs, test.sources)

			other, duplicate := seen[got]
			require.False(t, duplicate, "same key as %q", other)

			seen[got] = test.name
		})
	}
}

func TestCacheDir(t *testing.T) {
	user, err := os.UserCacheDir()
	if err != nil {
		_, err := cacheDir()
		require.Error(t, err)

		return
	}

	dir, err := cacheDir()
	require.NoError(t, err)
	require.Equal(t, filepath.Join(user, "eth2-val-tools", "opencl"), dir)
}

func TestProgramCacheRoundTrip(t *testing.T) {
	// The directory does not exist yet: store creates it.
	cache := &programCache{dir: filepath.Join(t.TempDir(), "nested", "opencl")}
	key := cacheKey("p", "d", "v", "1", "2", "-o", []string{"source"})
	program := bytes.Repeat([]byte{0x7f, 'E', 'L', 'F', 0, 1, 2, 3}, 1000)

	_, err := cache.load(key)
	require.ErrorIs(t, err, fs.ErrNotExist)

	require.NoError(t, cache.store(key, program))

	got, err := cache.load(key)
	require.NoError(t, err)
	require.Equal(t, program, got)

	// A second store replaces the entry.
	require.NoError(t, cache.store(key, []byte("another binary")))

	got, err = cache.load(key)
	require.NoError(t, err)
	require.Equal(t, []byte("another binary"), got)

	// Another key is another entry.
	_, err = cache.load(cacheKey("p", "d", "v", "1", "2", "-o", []string{"other"}))
	require.ErrorIs(t, err, fs.ErrNotExist)

	// Nothing but the entry is left behind.
	entries, err := os.ReadDir(cache.dir)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	require.Equal(t, key+".bin", entries[0].Name())
	require.Equal(t, filepath.Join(cache.dir, key+".bin"), cache.path(key))

	require.NoError(t, cache.remove(key))
	require.NoError(t, cache.remove(key), "removing a missing entry")

	_, err = cache.load(key)
	require.ErrorIs(t, err, fs.ErrNotExist)
}

func TestProgramCacheCorrupt(t *testing.T) {
	program := []byte("a compiled opencl program binary")

	tests := []struct {
		name    string
		corrupt func(content []byte) []byte
	}{
		{"empty", func([]byte) []byte { return nil }},
		{"header only", func(content []byte) []byte { return content[:cacheHeaderSize] }},
		{"truncated", func(content []byte) []byte { return content[:len(content)-1] }},
		{"extended", func(content []byte) []byte { return append(content, 0) }},
		{"magic", func(content []byte) []byte {
			content[0] ^= 0x01

			return content
		}},
		{"checksum", func(content []byte) []byte {
			content[len(cacheMagic)] ^= 0x01

			return content
		}},
		{"binary", func(content []byte) []byte {
			content[len(content)-1] ^= 0x80

			return content
		}},
		{"raw binary", func([]byte) []byte { return program }},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			cache := &programCache{dir: t.TempDir()}
			require.NoError(t, cache.store("key", program))

			content, err := os.ReadFile(cache.path("key"))
			require.NoError(t, err)
			require.Len(t, content, cacheHeaderSize+len(program))
			require.NoError(t, os.WriteFile(cache.path("key"), test.corrupt(content), 0o600))

			_, err = cache.load("key")
			require.ErrorIs(t, err, errCacheCorrupt)

			// The entry can be replaced.
			require.NoError(t, cache.store("key", program))

			got, err := cache.load("key")
			require.NoError(t, err)
			require.Equal(t, program, got)
		})
	}
}

func TestProgramCacheStoreFails(t *testing.T) {
	dir := t.TempDir()

	cache := &programCache{dir: dir}
	require.Error(t, cache.store("key", nil), "an empty binary")

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Empty(t, entries)

	// The cache directory is a file.
	file := filepath.Join(dir, "file")
	require.NoError(t, os.WriteFile(file, []byte("x"), 0o600))

	blocked := &programCache{dir: file}
	require.Error(t, blocked.store("key", []byte("binary")))

	_, err = blocked.load("key")
	require.Error(t, err)

	// The entry is a directory: the rename fails and the temporary file is removed.
	require.NoError(t, os.Mkdir(cache.path("key"), 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(cache.path("key"), "x"), []byte("x"), 0o600))
	require.Error(t, cache.store("key", []byte("binary")))
	require.Error(t, cache.remove("key"), "a directory with content is not removed")

	entries, err = os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, entries, 2, "the file and the directory, no temporary file")
}
