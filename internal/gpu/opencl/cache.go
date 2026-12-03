//go:build (linux || windows || darwin) && (amd64 || arm64)

package opencl

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

const (
	// cacheMagic starts every cache file; it changes with the file format.
	cacheMagic = "E2VTOCL1"
	// cacheHeaderSize is the size of the magic and the sha256 of the binary behind it.
	cacheHeaderSize = len(cacheMagic) + sha256.Size
	// cacheSuffix is the file name suffix of a cache entry.
	cacheSuffix = ".bin"
)

// errCacheCorrupt is the reason load gives for an entry that is not what store wrote.
var errCacheCorrupt = errors.New("the cache entry is corrupt")

// cacheKey identifies the binary of a program: it changes with the device, its driver,
// the build options and the sources. The inputs are hashed with their lengths, so no two
// lists of inputs give the same key.
func cacheKey(
	platform, device, vendor, driverVersion, deviceVersion, options string, sources []string,
) string {
	hash := sha256.New()

	write := func(value string) {
		var length [8]byte

		binary.LittleEndian.PutUint64(length[:], uint64(len(value)))
		hash.Write(length[:])
		hash.Write([]byte(value))
	}

	for _, value := range []string{
		platform, device, vendor, driverVersion, deviceVersion, options,
	} {
		write(value)
	}

	for _, source := range sources {
		write(source)
	}

	return hex.EncodeToString(hash.Sum(nil))
}

// cacheDir is the directory the program binaries are cached in.
func cacheDir() (string, error) {
	dir, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("no user cache directory: %w", err)
	}

	return filepath.Join(dir, "eth2-val-tools", "opencl"), nil
}

// programCache keeps compiled program binaries in one directory, a file per key. A file
// holds the magic, the sha256 of the binary and the binary, so that a truncated or
// damaged file is never handed to a driver.
type programCache struct {
	dir string
}

func (c *programCache) path(key string) string {
	return filepath.Join(c.dir, key+cacheSuffix)
}

// load returns the binary stored under key. The error is fs.ErrNotExist when there is
// none and errCacheCorrupt when the file is not what store wrote.
func (c *programCache) load(key string) ([]byte, error) {
	content, err := os.ReadFile(c.path(key))
	if err != nil {
		return nil, err
	}

	if len(content) <= cacheHeaderSize || string(content[:len(cacheMagic)]) != cacheMagic {
		return nil, errCacheCorrupt
	}

	program := content[cacheHeaderSize:]
	if sum := sha256.Sum256(program); !bytes.Equal(sum[:], content[len(cacheMagic):cacheHeaderSize]) {
		return nil, errCacheCorrupt
	}

	return program, nil
}

// store writes program under key: to a temporary file first, which then replaces the
// entry, so that a reader never sees a partial file.
func (c *programCache) store(key string, program []byte) error {
	if len(program) == 0 {
		return errors.New("refusing to cache an empty program binary")
	}

	if err := os.MkdirAll(c.dir, 0o755); err != nil {
		return fmt.Errorf("failed to create the cache directory: %w", err)
	}

	file, err := os.CreateTemp(c.dir, key+cacheSuffix+".tmp*")
	if err != nil {
		return fmt.Errorf("failed to create the cache file: %w", err)
	}

	sum := sha256.Sum256(program)

	content := make([]byte, 0, cacheHeaderSize+len(program))
	content = append(content, cacheMagic...)
	content = append(content, sum[:]...)
	content = append(content, program...)

	_, err = file.Write(content)
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}

	if err == nil {
		err = os.Rename(file.Name(), c.path(key))
	}

	if err != nil {
		_ = os.Remove(file.Name())

		return fmt.Errorf("failed to write the cache file: %w", err)
	}

	return nil
}

// remove deletes the entry of key; a missing entry is not an error.
func (c *programCache) remove(key string) error {
	if err := os.Remove(c.path(key)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("failed to delete the cache file: %w", err)
	}

	return nil
}
