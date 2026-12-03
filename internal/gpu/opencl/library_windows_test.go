//go:build windows && (amd64 || arm64)

package opencl

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLibraryNames(t *testing.T) {
	require.Equal(t, []string{"OpenCL.dll"}, libraryNames())
}

func TestOpenLibraryMissing(t *testing.T) {
	handle, err := openLibrary("eth2-val-tools-no-such-library.dll")
	require.Error(t, err)
	require.Zero(t, handle)
}
