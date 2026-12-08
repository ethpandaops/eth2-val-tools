//go:build (linux || windows) && (amd64 || arm64)

package cuda

import (
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// cuResult is the CUresult of the driver API.
type cuResult int32

const cuSuccess cuResult = 0

// driver is the part of the CUDA driver API the backend uses, bound at run time with
// purego. The driver library ships with every NVIDIA driver: no CUDA toolkit and no
// libcudart are involved.
//
// Handles (CUcontext, CUmodule, CUfunction, CUstream) are uintptr, a CUdevice is an
// int32 and a CUdeviceptr a uint64, as on every 64-bit platform of the driver. Host
// buffers are typed by what the backend copies: the kernel image as bytes, the prefix
// and the nodes as keccak lanes. A kernel parameter list is an array of pointers to the
// parameter values.
type driver struct {
	cuInit                    func(flags uint32) cuResult
	cuDeviceGetCount          func(count *int32) cuResult
	cuDeviceGet               func(device *int32, ordinal int32) cuResult
	cuDeviceGetName           func(name *byte, length int32, device int32) cuResult
	cuDeviceTotalMem          func(bytes *uintptr, device int32) cuResult
	cuDeviceGetAttribute      func(value *int32, attrib int32, device int32) cuResult
	cuDevicePrimaryCtxRetain  func(context *uintptr, device int32) cuResult
	cuDevicePrimaryCtxRelease func(device int32) cuResult
	cuCtxSetCurrent           func(context uintptr) cuResult
	cuModuleLoadData          func(module *uintptr, image *byte) cuResult
	cuModuleUnload            func(module uintptr) cuResult
	cuModuleGetFunction       func(function *uintptr, module uintptr, name string) cuResult
	cuFuncGetAttribute        func(value *int32, attrib int32, function uintptr) cuResult
	cuFuncSetAttribute        func(function uintptr, attrib int32, value int32) cuResult
	cuMemAlloc                func(pointer *uint64, size uintptr) cuResult
	cuMemFree                 func(pointer uint64) cuResult
	cuStreamCreate            func(stream *uintptr, flags uint32) cuResult
	cuStreamDestroy           func(stream uintptr) cuResult
	cuStreamSynchronize       func(stream uintptr) cuResult
	cuMemcpyHtoDAsync         func(dst uint64, src *uint64, size uintptr, stream uintptr) cuResult
	cuMemcpyDtoHAsync         func(dst *uint64, src uint64, size uintptr, stream uintptr) cuResult
	cuLaunchKernel            func(function uintptr, gridX, gridY, gridZ, blockX, blockY, blockZ,
		sharedMemory uint32, stream uintptr, params, extra *unsafe.Pointer) cuResult
	cuGetErrorName   func(rc cuResult, name **byte) cuResult
	cuGetErrorString func(rc cuResult, description **byte) cuResult
}

// symbol binds one field of a driver to the library symbol it calls.
type symbol struct {
	target any // pointer to the func field
	name   string
}

// symbols lists every entry point of the driver with the field it is bound to.
func (d *driver) symbols() []symbol {
	return []symbol{
		{&d.cuInit, "cuInit"},
		{&d.cuDeviceGetCount, "cuDeviceGetCount"},
		{&d.cuDeviceGet, "cuDeviceGet"},
		{&d.cuDeviceGetName, "cuDeviceGetName"},
		{&d.cuDeviceTotalMem, "cuDeviceTotalMem_v2"},
		{&d.cuDeviceGetAttribute, "cuDeviceGetAttribute"},
		{&d.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"},
		{&d.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2"},
		{&d.cuCtxSetCurrent, "cuCtxSetCurrent"},
		{&d.cuModuleLoadData, "cuModuleLoadData"},
		{&d.cuModuleUnload, "cuModuleUnload"},
		{&d.cuModuleGetFunction, "cuModuleGetFunction"},
		{&d.cuFuncGetAttribute, "cuFuncGetAttribute"},
		{&d.cuFuncSetAttribute, "cuFuncSetAttribute"},
		{&d.cuMemAlloc, "cuMemAlloc_v2"},
		{&d.cuMemFree, "cuMemFree_v2"},
		{&d.cuStreamCreate, "cuStreamCreate"},
		{&d.cuStreamDestroy, "cuStreamDestroy_v2"},
		{&d.cuStreamSynchronize, "cuStreamSynchronize"},
		{&d.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"},
		{&d.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2"},
		{&d.cuLaunchKernel, "cuLaunchKernel"},
		{&d.cuGetErrorName, "cuGetErrorName"},
		{&d.cuGetErrorString, "cuGetErrorString"},
	}
}

var driverOnce = sync.OnceValues(func() (*driver, error) {
	library, err := openLibrary()
	if err != nil {
		return nil, err
	}

	d := &driver{}
	if err := bindSymbols(library, d.symbols()); err != nil {
		return nil, err
	}

	if rc := d.cuInit(0); rc != cuSuccess {
		return nil, d.wrap("cuInit", rc)
	}

	return d, nil
})

// loadDriver opens the driver library, binds its symbols and initialises the driver,
// once per process. Every call returns the same driver or the same error. The library
// stays loaded: the driver cannot be torn down.
func loadDriver() (*driver, error) {
	return driverOnce()
}

// bindSymbols binds every symbol to its entry point in library.
func bindSymbols(library uintptr, symbols []symbol) error {
	for _, s := range symbols {
		if err := bindSymbol(library, s); err != nil {
			return err
		}
	}

	return nil
}

// bindSymbol binds one symbol. purego panics on a signature it cannot call: the panic
// is turned into an error.
func bindSymbol(library uintptr, s symbol) (err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			err = fmt.Errorf("failed to bind %s of the nvidia driver: %v", s.name, recovered)
		}
	}()

	address, err := lookupSymbol(library, s.name)
	if err != nil {
		return fmt.Errorf("missing symbol %s in the nvidia driver: %w", s.name, err)
	}

	purego.RegisterFunc(s.target, address)

	return nil
}

// wrap turns the failure rc of a driver call into the error
// "cuX: CUDA_ERROR_NAME: description".
func (d *driver) wrap(call string, rc cuResult) error {
	var name, description *byte

	if d.cuGetErrorName(rc, &name) != cuSuccess || name == nil {
		return fmt.Errorf("%s: cuda error %d", call, int32(rc))
	}

	if d.cuGetErrorString(rc, &description) != cuSuccess || description == nil {
		return fmt.Errorf("%s: %s", call, cString(name))
	}

	return fmt.Errorf("%s: %s: %s", call, cString(name), cString(description))
}

// cString copies a NUL-terminated C string.
//
//nolint:gosec // G103: the string is the driver's memory, there is no Go value to read it from
func cString(p *byte) string {
	if p == nil {
		return ""
	}

	length := 0
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), length)) != 0 {
		length++
	}

	return string(unsafe.Slice(p, length))
}
