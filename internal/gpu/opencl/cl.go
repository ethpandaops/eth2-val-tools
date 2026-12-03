//go:build (linux || windows || darwin) && (amd64 || arm64)

//nolint:gosec // G103: this file is the binding of the OpenCL C API, which takes pointers
package opencl

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// OpenCL constants (from CL/cl.h): the headers are not needed at build time.
const (
	clSuccess int32 = 0

	clDeviceNotFound      int32 = -1
	clPlatformNotFoundKHR int32 = -1001

	clDeviceTypeCPU uint64 = 1 << 1
	clDeviceTypeGPU uint64 = 1 << 2

	clPlatformName uint32 = 0x0902

	clDeviceMaxWorkGroupSize uint32 = 0x1004
	clDeviceMaxMemAllocSize  uint32 = 0x1010
	clDeviceGlobalMemSize    uint32 = 0x101F
	clDeviceName             uint32 = 0x102B
	clDeviceVendor           uint32 = 0x102C
	clDriverVersion          uint32 = 0x102D
	clDeviceVersion          uint32 = 0x102F

	clMemReadWrite uint64 = 1 << 0
	clMemReadOnly  uint64 = 1 << 2

	clProgramBinarySizes uint32 = 0x1165
	clProgramBinaries    uint32 = 0x1166
	clProgramBuildLog    uint32 = 0x1183

	clTrue uint32 = 1
)

// clErrorNames holds the symbolic names of the status codes a driver returns for the
// calls of this package.
var clErrorNames = map[int32]string{
	-1:    "CL_DEVICE_NOT_FOUND",
	-2:    "CL_DEVICE_NOT_AVAILABLE",
	-3:    "CL_COMPILER_NOT_AVAILABLE",
	-4:    "CL_MEM_OBJECT_ALLOCATION_FAILURE",
	-5:    "CL_OUT_OF_RESOURCES",
	-6:    "CL_OUT_OF_HOST_MEMORY",
	-9:    "CL_IMAGE_FORMAT_MISMATCH",
	-11:   "CL_BUILD_PROGRAM_FAILURE",
	-13:   "CL_MISALIGNED_SUB_BUFFER_OFFSET",
	-14:   "CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST",
	-15:   "CL_COMPILE_PROGRAM_FAILURE",
	-16:   "CL_LINKER_NOT_AVAILABLE",
	-17:   "CL_LINK_PROGRAM_FAILURE",
	-30:   "CL_INVALID_VALUE",
	-31:   "CL_INVALID_DEVICE_TYPE",
	-32:   "CL_INVALID_PLATFORM",
	-33:   "CL_INVALID_DEVICE",
	-34:   "CL_INVALID_CONTEXT",
	-35:   "CL_INVALID_QUEUE_PROPERTIES",
	-36:   "CL_INVALID_COMMAND_QUEUE",
	-37:   "CL_INVALID_HOST_PTR",
	-38:   "CL_INVALID_MEM_OBJECT",
	-42:   "CL_INVALID_BINARY",
	-43:   "CL_INVALID_BUILD_OPTIONS",
	-44:   "CL_INVALID_PROGRAM",
	-45:   "CL_INVALID_PROGRAM_EXECUTABLE",
	-46:   "CL_INVALID_KERNEL_NAME",
	-47:   "CL_INVALID_KERNEL_DEFINITION",
	-48:   "CL_INVALID_KERNEL",
	-49:   "CL_INVALID_ARG_INDEX",
	-50:   "CL_INVALID_ARG_VALUE",
	-51:   "CL_INVALID_ARG_SIZE",
	-52:   "CL_INVALID_KERNEL_ARGS",
	-53:   "CL_INVALID_WORK_DIMENSION",
	-54:   "CL_INVALID_WORK_GROUP_SIZE",
	-55:   "CL_INVALID_WORK_ITEM_SIZE",
	-56:   "CL_INVALID_GLOBAL_OFFSET",
	-57:   "CL_INVALID_EVENT_WAIT_LIST",
	-58:   "CL_INVALID_EVENT",
	-59:   "CL_INVALID_OPERATION",
	-61:   "CL_INVALID_BUFFER_SIZE",
	-63:   "CL_INVALID_GLOBAL_WORK_SIZE",
	-1001: "CL_PLATFORM_NOT_FOUND_KHR",
}

// statusError is a failed OpenCL call.
type statusError struct {
	call string
	code int32
}

func (e *statusError) Error() string {
	if name, ok := clErrorNames[e.code]; ok {
		return fmt.Sprintf("%s failed: %s (%d)", e.call, name, e.code)
	}

	return fmt.Sprintf("%s failed: opencl error %d", e.call, e.code)
}

// clError turns the status code of an OpenCL call into an error; nil for CL_SUCCESS.
func clError(call string, code int32) error {
	if code == clSuccess {
		return nil
	}

	return &statusError{call: call, code: code}
}

// clLib holds the entry points of the OpenCL ICD loader. The handles (cl_platform_id,
// cl_device_id, cl_context, cl_mem, ...) are opaque pointers and passed as uintptr.
type clLib struct {
	path string

	getPlatformIDs  func(num uint32, platforms *uintptr, numRet *uint32) int32
	getPlatformInfo func(platform uintptr, param uint32, size uintptr, value unsafe.Pointer,
		sizeRet *uintptr) int32
	getDeviceIDs func(platform uintptr, deviceType uint64, num uint32, devices *uintptr,
		numRet *uint32) int32
	getDeviceInfo func(device uintptr, param uint32, size uintptr, value unsafe.Pointer,
		sizeRet *uintptr) int32
	createContext func(properties *uintptr, num uint32, devices *uintptr, notify, userData uintptr,
		errRet *int32) uintptr
	releaseContext          func(context uintptr) int32
	createCommandQueue      func(context, device uintptr, properties uint64, errRet *int32) uintptr
	releaseCommandQueue     func(queue uintptr) int32
	createProgramWithSource func(context uintptr, count uint32, sources **byte, lengths *uintptr,
		errRet *int32) uintptr
	createProgramWithBinary func(context uintptr, num uint32, devices *uintptr, lengths *uintptr,
		binaries **byte, binaryStatus *int32, errRet *int32) uintptr
	buildProgram func(program uintptr, num uint32, devices *uintptr, options *byte,
		notify, userData uintptr) int32
	getProgramBuildInfo func(program, device uintptr, param uint32, size uintptr,
		value unsafe.Pointer, sizeRet *uintptr) int32
	getProgramInfo func(program uintptr, param uint32, size uintptr, value unsafe.Pointer,
		sizeRet *uintptr) int32
	releaseProgram func(program uintptr) int32
	createKernel   func(program uintptr, name *byte, errRet *int32) uintptr
	releaseKernel  func(kernel uintptr) int32
	setKernelArg   func(kernel uintptr, index uint32, size uintptr, value unsafe.Pointer) int32
	createBuffer   func(context uintptr, flags uint64, size uintptr, hostPtr unsafe.Pointer,
		errRet *int32) uintptr
	releaseMemObject   func(mem uintptr) int32
	enqueueWriteBuffer func(queue, buffer uintptr, blocking uint32, offset, size uintptr,
		ptr unsafe.Pointer, numEvents uint32, waitList, event *uintptr) int32
	enqueueReadBuffer func(queue, buffer uintptr, blocking uint32, offset, size uintptr,
		ptr unsafe.Pointer, numEvents uint32, waitList, event *uintptr) int32
	enqueueNDRangeKernel func(queue, kernel uintptr, dim uint32, globalOffset, globalSize,
		localSize *uintptr, numEvents uint32, waitList, event *uintptr) int32
	flush  func(queue uintptr) int32
	finish func(queue uintptr) int32
}

// loadCL loads the OpenCL ICD loader and binds its symbols, once per process.
var loadCL = sync.OnceValues(openCL)

func openCL() (*clLib, error) {
	names := libraryNames()
	failures := make([]error, 0, len(names))

	for _, name := range names {
		handle, err := openLibrary(name)
		if err != nil {
			failures = append(failures, fmt.Errorf("%s: %w", name, err))

			continue
		}

		lib := &clLib{path: name}
		if err := lib.bind(handle); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}

		return lib, nil
	}

	return nil, fmt.Errorf("the opencl library was not found: %w", errors.Join(failures...))
}

// bind binds every entry point of the library behind handle.
func (l *clLib) bind(handle uintptr) error {
	symbols := []struct {
		name string
		fptr any
	}{
		{"clGetPlatformIDs", &l.getPlatformIDs},
		{"clGetPlatformInfo", &l.getPlatformInfo},
		{"clGetDeviceIDs", &l.getDeviceIDs},
		{"clGetDeviceInfo", &l.getDeviceInfo},
		{"clCreateContext", &l.createContext},
		{"clReleaseContext", &l.releaseContext},
		{"clCreateCommandQueue", &l.createCommandQueue},
		{"clReleaseCommandQueue", &l.releaseCommandQueue},
		{"clCreateProgramWithSource", &l.createProgramWithSource},
		{"clCreateProgramWithBinary", &l.createProgramWithBinary},
		{"clBuildProgram", &l.buildProgram},
		{"clGetProgramBuildInfo", &l.getProgramBuildInfo},
		{"clGetProgramInfo", &l.getProgramInfo},
		{"clReleaseProgram", &l.releaseProgram},
		{"clCreateKernel", &l.createKernel},
		{"clReleaseKernel", &l.releaseKernel},
		{"clSetKernelArg", &l.setKernelArg},
		{"clCreateBuffer", &l.createBuffer},
		{"clReleaseMemObject", &l.releaseMemObject},
		{"clEnqueueWriteBuffer", &l.enqueueWriteBuffer},
		{"clEnqueueReadBuffer", &l.enqueueReadBuffer},
		{"clEnqueueNDRangeKernel", &l.enqueueNDRangeKernel},
		{"clFlush", &l.flush},
		{"clFinish", &l.finish},
	}

	for _, symbol := range symbols {
		if err := bindSymbol(handle, symbol.name, symbol.fptr); err != nil {
			return err
		}
	}

	return nil
}

// bindSymbol points the Go function behind fptr at the C function name of the library.
// purego panics when the symbol is missing; the panic becomes an error.
func bindSymbol(handle uintptr, name string, fptr any) (err error) {
	defer func() {
		if reason := recover(); reason != nil {
			err = fmt.Errorf("missing symbol %s (OpenCL 1.2 required): %v", name, reason)
		}
	}()

	purego.RegisterLibFunc(fptr, handle, name)

	return nil
}

// platformIDs lists the platforms of the installed drivers; none is not an error.
func (l *clLib) platformIDs() ([]uintptr, error) {
	var count uint32

	code := l.getPlatformIDs(0, nil, &count)
	if code == clPlatformNotFoundKHR || (code == clSuccess && count == 0) {
		return nil, nil
	}

	if err := clError("clGetPlatformIDs", code); err != nil {
		return nil, err
	}

	ids := make([]uintptr, count)
	if err := clError("clGetPlatformIDs", l.getPlatformIDs(count, &ids[0], &count)); err != nil {
		return nil, err
	}

	return ids[:min(int(count), len(ids))], nil
}

// platformString reads a string parameter of a platform.
func (l *clLib) platformString(platform uintptr, param uint32) (string, error) {
	var size uintptr
	if err := clError("clGetPlatformInfo",
		l.getPlatformInfo(platform, param, 0, nil, &size)); err != nil {
		return "", err
	}

	if size == 0 {
		return "", nil
	}

	value := make([]byte, size)
	if err := clError("clGetPlatformInfo",
		l.getPlatformInfo(platform, param, size, unsafe.Pointer(&value[0]), nil)); err != nil {
		return "", err
	}

	return cleanString(value), nil
}

// deviceIDs lists the devices of a platform that match the type mask, in the order of
// the platform; none is not an error.
func (l *clLib) deviceIDs(platform uintptr, deviceTypes uint64) ([]uintptr, error) {
	var count uint32

	code := l.getDeviceIDs(platform, deviceTypes, 0, nil, &count)
	if code == clDeviceNotFound || (code == clSuccess && count == 0) {
		return nil, nil
	}

	if err := clError("clGetDeviceIDs", code); err != nil {
		return nil, err
	}

	ids := make([]uintptr, count)
	if err := clError("clGetDeviceIDs",
		l.getDeviceIDs(platform, deviceTypes, count, &ids[0], &count)); err != nil {
		return nil, err
	}

	return ids[:min(int(count), len(ids))], nil
}

// deviceString reads a string parameter of a device.
func (l *clLib) deviceString(device uintptr, param uint32) (string, error) {
	var size uintptr
	if err := clError("clGetDeviceInfo",
		l.getDeviceInfo(device, param, 0, nil, &size)); err != nil {
		return "", err
	}

	if size == 0 {
		return "", nil
	}

	value := make([]byte, size)
	if err := clError("clGetDeviceInfo",
		l.getDeviceInfo(device, param, size, unsafe.Pointer(&value[0]), nil)); err != nil {
		return "", err
	}

	return cleanString(value), nil
}

// deviceUint64 reads a cl_ulong parameter of a device.
func (l *clLib) deviceUint64(device uintptr, param uint32) (uint64, error) {
	var value uint64
	if err := clError("clGetDeviceInfo", l.getDeviceInfo(device, param, unsafe.Sizeof(value),
		unsafe.Pointer(&value), nil)); err != nil {
		return 0, err
	}

	return value, nil
}

// deviceSize reads a size_t parameter of a device.
func (l *clLib) deviceSize(device uintptr, param uint32) (uintptr, error) {
	var value uintptr
	if err := clError("clGetDeviceInfo", l.getDeviceInfo(device, param, unsafe.Sizeof(value),
		unsafe.Pointer(&value), nil)); err != nil {
		return 0, err
	}

	return value, nil
}

// buildLog returns what the compiler of the driver printed for program, "" if nothing.
func (l *clLib) buildLog(program, device uintptr) string {
	var size uintptr
	if l.getProgramBuildInfo(program, device, clProgramBuildLog, 0, nil, &size) != clSuccess ||
		size == 0 {
		return ""
	}

	value := make([]byte, size)
	if l.getProgramBuildInfo(program, device, clProgramBuildLog, size,
		unsafe.Pointer(&value[0]), nil) != clSuccess {
		return ""
	}

	return cleanString(value)
}

// programBinary returns the binary of a program built for one device.
func (l *clLib) programBinary(program uintptr) ([]byte, error) {
	var size uintptr
	if err := clError("clGetProgramInfo(CL_PROGRAM_BINARY_SIZES)", l.getProgramInfo(program,
		clProgramBinarySizes, unsafe.Sizeof(size), unsafe.Pointer(&size), nil)); err != nil {
		return nil, err
	}

	if size == 0 {
		return nil, errors.New("the driver has no binary for the program")
	}

	binary := make([]byte, size)
	pointer := &binary[0]

	if err := clError("clGetProgramInfo(CL_PROGRAM_BINARIES)", l.getProgramInfo(program,
		clProgramBinaries, unsafe.Sizeof(pointer), unsafe.Pointer(&pointer), nil)); err != nil {
		return nil, err
	}

	return binary, nil
}

// setArgMem sets argument index of kernel to a buffer.
func (l *clLib) setArgMem(kernel uintptr, index uint32, mem uintptr) error {
	return clError("clSetKernelArg", l.setKernelArg(kernel, index, unsafe.Sizeof(mem),
		unsafe.Pointer(&mem)))
}

// setArgUint32 sets argument index of kernel to a cl_uint.
func (l *clLib) setArgUint32(kernel uintptr, index, value uint32) error {
	return clError("clSetKernelArg", l.setKernelArg(kernel, index, unsafe.Sizeof(value),
		unsafe.Pointer(&value)))
}

// writeBuffer copies data to the start of buffer and waits for the copy.
func (l *clLib) writeBuffer(queue, buffer uintptr, data []byte) error {
	if len(data) == 0 {
		return nil
	}

	code := l.enqueueWriteBuffer(queue, buffer, clTrue, 0, uintptr(len(data)),
		unsafe.Pointer(&data[0]), 0, nil, nil)

	runtime.KeepAlive(data)

	return clError("clEnqueueWriteBuffer", code)
}

// readBuffer fills out with the bytes of buffer from offset on. It waits for the
// commands queued before it and for the copy.
func (l *clLib) readBuffer(queue, buffer uintptr, offset uintptr, out []byte) error {
	if len(out) == 0 {
		return nil
	}

	code := l.enqueueReadBuffer(queue, buffer, clTrue, offset, uintptr(len(out)),
		unsafe.Pointer(&out[0]), 0, nil, nil)

	runtime.KeepAlive(out)

	return clError("clEnqueueReadBuffer", code)
}

// cleanString turns a NUL-terminated C string into a trimmed Go string.
func cleanString(value []byte) string {
	text := string(value)
	if end := strings.IndexByte(text, 0); end >= 0 {
		text = text[:end]
	}

	return strings.TrimSpace(text)
}

// cString returns a NUL-terminated copy of s.
func cString(s string) []byte {
	value := make([]byte, len(s)+1)
	copy(value, s)

	return value
}
