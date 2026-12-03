//go:build (linux || darwin) && (amd64 || arm64)

package opencl

import (
	"errors"
	"runtime"

	"github.com/ebitengine/purego"
)

// libraryNames lists the names the OpenCL ICD loader is looked up under, in order.
func libraryNames() []string {
	return libraryNamesFor(runtime.GOOS)
}

// libraryNamesFor is libraryNames for the given GOOS. The versioned name comes first:
// the unversioned one only exists where the development package is installed.
func libraryNamesFor(goos string) []string {
	if goos == "darwin" {
		return []string{"/System/Library/Frameworks/OpenCL.framework/OpenCL"}
	}

	return []string{"libOpenCL.so.1", "libOpenCL.so"}
}

// openLibrary loads the shared library name and returns its handle.
func openLibrary(name string) (uintptr, error) {
	handle, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return 0, err
	}

	if handle == 0 {
		return 0, errors.New("dlopen returned no handle")
	}

	return handle, nil
}
