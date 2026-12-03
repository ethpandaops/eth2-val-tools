//go:build (linux || windows || darwin) && (amd64 || arm64)

package opencl

import (
	"errors"
	"os"
	"reflect"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
)

// testLibrary returns the bound OpenCL library, or skips the test without one. On macOS
// the backend is off unless EnvDarwin is set, and so are the tests against the library:
// Apple's deprecated OpenCL does not behave like a conformant one on every machine.
func testLibrary(t *testing.T) *clLib {
	t.Helper()

	if !darwinEnabled(runtime.GOOS, os.Getenv) {
		t.Skipf("opencl is disabled on macOS (%s=1 enables it)", EnvDarwin)
	}

	lib, err := loadCL()
	if err != nil {
		missingOpenCL(t, "no opencl library: %v", err)
	}

	require.NotNil(t, lib)

	return lib
}

func TestCLError(t *testing.T) {
	require.NoError(t, clError("clFinish", clSuccess))

	tests := []struct {
		name string
		code int32
		want string
	}{
		{"device not found", -1, "clGetDeviceIDs failed: CL_DEVICE_NOT_FOUND (-1)"},
		{"allocation", -4, "clGetDeviceIDs failed: CL_MEM_OBJECT_ALLOCATION_FAILURE (-4)"},
		{"resources", -5, "clGetDeviceIDs failed: CL_OUT_OF_RESOURCES (-5)"},
		{"host memory", -6, "clGetDeviceIDs failed: CL_OUT_OF_HOST_MEMORY (-6)"},
		{"build", -11, "clGetDeviceIDs failed: CL_BUILD_PROGRAM_FAILURE (-11)"},
		{"binary", -42, "clGetDeviceIDs failed: CL_INVALID_BINARY (-42)"},
		{"kernel name", -46, "clGetDeviceIDs failed: CL_INVALID_KERNEL_NAME (-46)"},
		{"group size", -54, "clGetDeviceIDs failed: CL_INVALID_WORK_GROUP_SIZE (-54)"},
		{"buffer size", -61, "clGetDeviceIDs failed: CL_INVALID_BUFFER_SIZE (-61)"},
		{"no platform", -1001, "clGetDeviceIDs failed: CL_PLATFORM_NOT_FOUND_KHR (-1001)"},
		{"unknown", -9999, "clGetDeviceIDs failed: opencl error -9999"},
		{"positive", 7, "clGetDeviceIDs failed: opencl error 7"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := clError("clGetDeviceIDs", test.code)
			require.EqualError(t, err, test.want)

			var status *statusError

			require.ErrorAs(t, err, &status)
			require.Equal(t, test.code, status.code)
			require.Equal(t, "clGetDeviceIDs", status.call)
		})
	}
}

func TestCLErrorNamesAreUnique(t *testing.T) {
	seen := make(map[string]int32, len(clErrorNames))

	for code, name := range clErrorNames {
		require.Negative(t, code)
		require.Regexp(t, `^CL_[A-Z_]+$`, name)

		other, duplicate := seen[name]
		require.False(t, duplicate, "%s names %d and %d", name, code, other)

		seen[name] = code
	}
}

func TestCleanString(t *testing.T) {
	tests := []struct {
		name  string
		value []byte
		want  string
	}{
		{"terminated", []byte("NVIDIA CUDA\x00"), "NVIDIA CUDA"},
		{"not terminated", []byte("pocl"), "pocl"},
		{"padded", []byte("  Intel(R) Arc \x00"), "Intel(R) Arc"},
		{"bytes behind the terminator", []byte("name\x00junk\x00"), "name"},
		{"empty", []byte{0}, ""},
		{"nil", nil, ""},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.want, cleanString(test.value))
		})
	}
}

func TestCString(t *testing.T) {
	require.Equal(t, []byte{0}, cString(""))
	require.Equal(t, []byte("-cl-std=CL1.2\x00"), cString("-cl-std=CL1.2"))
}

func TestLoadCL(t *testing.T) {
	lib := testLibrary(t)

	again, err := loadCL()
	require.NoError(t, err)
	require.Same(t, lib, again)
	require.Contains(t, libraryNames(), lib.path)

	// Every entry point is bound.
	value := reflect.ValueOf(lib).Elem()
	bound := 0

	for i := range value.NumField() {
		if field := value.Field(i); field.Kind() == reflect.Func {
			require.False(t, field.IsNil(), "%s is not bound", value.Type().Field(i).Name)

			bound++
		}
	}

	require.Equal(t, 24, bound)
}

func TestBindSymbol(t *testing.T) {
	lib := testLibrary(t)

	handle, err := openLibrary(lib.path)
	require.NoError(t, err)

	t.Run("present", func(t *testing.T) {
		var finish func(queue uintptr) int32

		require.NoError(t, bindSymbol(handle, "clFinish", &finish))
		require.NotNil(t, finish)
	})

	t.Run("missing", func(t *testing.T) {
		var missing func() int32

		err := bindSymbol(handle, "clEth2ValToolsNoSuchFunction", &missing)
		require.ErrorContains(t, err,
			"missing symbol clEth2ValToolsNoSuchFunction (OpenCL 1.2 required)")
		require.Nil(t, missing)
	})

	t.Run("not a function", func(t *testing.T) {
		var number int

		err := bindSymbol(handle, "clFinish", &number)
		require.ErrorContains(t, err, "clFinish")
	})
}

func TestPlatformsAndDevices(t *testing.T) {
	lib := testLibrary(t)

	platforms, err := lib.platformIDs()
	require.NoError(t, err)

	for _, platform := range platforms {
		name, err := lib.platformString(platform, clPlatformName)
		require.NoError(t, err)
		require.NotEmpty(t, name)

		devices, err := lib.deviceIDs(platform, clDeviceTypeGPU|clDeviceTypeCPU)
		require.NoError(t, err)

		for _, device := range devices {
			name, err := lib.deviceString(device, clDeviceName)
			require.NoError(t, err)
			require.NotEmpty(t, name)

			memory, err := lib.deviceUint64(device, clDeviceGlobalMemSize)
			require.NoError(t, err)
			require.NotZero(t, memory)

			group, err := lib.deviceSize(device, clDeviceMaxWorkGroupSize)
			require.NoError(t, err)
			require.NotZero(t, group)

			// A parameter that does not exist is an error, not an empty value.
			_, err = lib.deviceString(device, 0xFFFF)
			require.Error(t, err)

			var status *statusError

			require.True(t, errors.As(err, &status))
			require.Equal(t, "clGetDeviceInfo", status.call)
		}

		_, err = lib.platformString(platform, 0xFFFF)
		require.Error(t, err)
	}
}
