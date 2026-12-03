//go:build windows && (amd64 || arm64)

package cuda

import (
	"fmt"
	"syscall"
)

// libraryName is the CUDA driver library the NVIDIA driver installs into System32.
const libraryName = "nvcuda.dll"

// openLibrary loads the CUDA driver library of the NVIDIA driver.
func openLibrary() (uintptr, error) {
	return openNamed(libraryName)
}

// openNamed loads the library name. The error carries the loader's reason.
func openNamed(name string) (uintptr, error) {
	library, err := syscall.LoadLibrary(name)
	if err != nil {
		return 0, fmt.Errorf("no nvidia driver: %s not found (%w)", name, err)
	}

	return uintptr(library), nil
}

// lookupSymbol returns the address of the symbol name in library.
func lookupSymbol(library uintptr, name string) (uintptr, error) {
	return syscall.GetProcAddress(syscall.Handle(library), name)
}
