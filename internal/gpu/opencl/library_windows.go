//go:build windows && (amd64 || arm64)

package opencl

import (
	"errors"
	"syscall"
)

// libraryNames lists the names the OpenCL ICD loader is looked up under, in order.
func libraryNames() []string {
	return []string{"OpenCL.dll"}
}

// openLibrary loads the DLL name and returns its handle.
func openLibrary(name string) (uintptr, error) {
	handle, err := syscall.LoadLibrary(name)
	if err != nil {
		return 0, err
	}

	if handle == 0 {
		return 0, errors.New("LoadLibrary returned no handle")
	}

	return uintptr(handle), nil
}
