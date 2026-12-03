//go:build linux && (amd64 || arm64)

package cuda

import (
	"fmt"

	"github.com/ebitengine/purego"
)

// libraryNames are the names the driver library is looked up under, in order:
// libcuda.so.1 ships with the driver, libcuda.so only with its development package.
var libraryNames = []string{"libcuda.so.1", "libcuda.so"}

// openLibrary loads the CUDA driver library of the NVIDIA driver.
func openLibrary() (uintptr, error) {
	return openFirst(libraryNames)
}

// openFirst loads the first of names the dynamic linker finds. The error names the
// first one and carries the linker's reason for it.
func openFirst(names []string) (uintptr, error) {
	var first error

	for _, name := range names {
		library, err := purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err == nil {
			return library, nil
		}

		if first == nil {
			first = fmt.Errorf("no nvidia driver: %s not found (%w)", name, err)
		}
	}

	if first == nil {
		first = fmt.Errorf("no nvidia driver: no library name to look for")
	}

	return 0, first
}

// lookupSymbol returns the address of the symbol name in library.
func lookupSymbol(library uintptr, name string) (uintptr, error) {
	return purego.Dlsym(library, name)
}
