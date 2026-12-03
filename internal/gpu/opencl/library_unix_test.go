//go:build (linux || darwin) && (amd64 || arm64)

package opencl

import (
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLibraryNamesFor(t *testing.T) {
	tests := []struct {
		goos string
		want []string
	}{
		{"linux", []string{"libOpenCL.so.1", "libOpenCL.so"}},
		{"darwin", []string{"/System/Library/Frameworks/OpenCL.framework/OpenCL"}},
	}

	for _, test := range tests {
		t.Run(test.goos, func(t *testing.T) {
			require.Equal(t, test.want, libraryNamesFor(test.goos))
		})
	}

	require.Equal(t, libraryNamesFor(runtime.GOOS), libraryNames())
}

func TestOpenLibraryMissing(t *testing.T) {
	handle, err := openLibrary("libeth2-val-tools-no-such-library.so.1")
	require.Error(t, err)
	require.Zero(t, handle)
}

// TestOpenLibrary loads the ICD loader under one of its names, where it is installed.
func TestOpenLibrary(t *testing.T) {
	if _, err := loadCL(); err != nil {
		t.Skipf("no opencl library: %v", err)
	}

	opened := 0

	for _, name := range libraryNames() {
		handle, err := openLibrary(name)
		if err != nil {
			continue
		}

		require.NotZero(t, handle)

		opened++
	}

	require.Positive(t, opened)
}
