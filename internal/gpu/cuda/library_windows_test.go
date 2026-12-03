//go:build windows && (amd64 || arm64)

package cuda

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestOpenNamed(t *testing.T) {
	t.Run("no library found", func(t *testing.T) {
		library, err := openNamed("pqvrf-missing.dll")
		require.ErrorContains(t, err, "no nvidia driver: pqvrf-missing.dll not found")
		require.Zero(t, library)
	})

	t.Run("system library", func(t *testing.T) {
		// kernel32 stands in for the driver: every Windows machine can load it.
		library, err := openNamed("kernel32.dll")
		require.NoError(t, err)
		require.NotZero(t, library)

		address, err := lookupSymbol(library, "GetCurrentProcessId")
		require.NoError(t, err)
		require.NotZero(t, address)

		_, err = lookupSymbol(library, "PqvrfNoSuchSymbol")
		require.Error(t, err)
	})
}

func TestOpenLibrary(t *testing.T) {
	library, err := openLibrary()
	if err != nil {
		require.ErrorContains(t, err, "no nvidia driver: nvcuda.dll not found")
		t.Skipf("no cuda gpu: %v", err)
	}

	require.NotZero(t, library)

	address, err := lookupSymbol(library, "cuInit")
	require.NoError(t, err)
	require.NotZero(t, address)
}
