//go:build linux && (amd64 || arm64)

package cuda

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestOpenFirst(t *testing.T) {
	t.Run("no library found", func(t *testing.T) {
		library, err := openFirst([]string{"libpqvrf-missing.so.1", "libpqvrf-missing.so"})
		require.ErrorContains(t, err, "no nvidia driver: libpqvrf-missing.so.1 not found")
		require.Zero(t, library)
	})

	t.Run("no name", func(t *testing.T) {
		library, err := openFirst(nil)
		require.ErrorContains(t, err, "no nvidia driver")
		require.Zero(t, library)
	})

	t.Run("falls back to the next name", func(t *testing.T) {
		// The C library stands in for the driver: it is what a Linux machine without
		// an NVIDIA driver can load.
		const libc = "libc.so.6"

		if _, err := openFirst([]string{libc}); err != nil {
			t.Skipf("no %s on this machine: %v", libc, err)
		}

		library, err := openFirst([]string{"libpqvrf-missing.so.1", libc})
		require.NoError(t, err)
		require.NotZero(t, library)

		address, err := lookupSymbol(library, "strlen")
		require.NoError(t, err)
		require.NotZero(t, address)

		_, err = lookupSymbol(library, "pqvrf_no_such_symbol")
		require.Error(t, err)
	})
}

func TestOpenLibrary(t *testing.T) {
	require.Equal(t, []string{"libcuda.so.1", "libcuda.so"}, libraryNames)

	library, err := openLibrary()
	if err != nil {
		require.ErrorContains(t, err, "no nvidia driver: libcuda.so.1 not found")
		t.Skipf("no cuda gpu: %v", err)
	}

	require.NotZero(t, library)

	address, err := lookupSymbol(library, "cuInit")
	require.NoError(t, err)
	require.NotZero(t, address)
}
