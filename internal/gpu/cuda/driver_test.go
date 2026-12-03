//go:build (linux || windows) && (amd64 || arm64)

package cuda

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// requireDriver loads the driver and skips the test on a machine without one.
func requireDriver(t *testing.T) *driver {
	t.Helper()

	drv, err := loadDriver()
	if err != nil {
		t.Skipf("no cuda gpu: %v", err)
	}

	require.NotNil(t, drv)

	return drv
}

func TestLoadDriver(t *testing.T) {
	drv := requireDriver(t)

	again, err := loadDriver()
	require.NoError(t, err)
	require.Same(t, drv, again)

	symbols := drv.symbols()
	names := make(map[string]struct{}, len(symbols))

	for _, s := range symbols {
		assert.False(t, reflect.ValueOf(s.target).Elem().IsNil(), "%s is not bound", s.name)

		names[s.name] = struct{}{}
	}

	// Every field of the driver is in the table, under a name of its own.
	require.Len(t, names, len(symbols))
	require.Equal(t, reflect.TypeFor[driver]().NumField(), len(symbols))

	var count int32

	require.Equal(t, cuSuccess, drv.cuDeviceGetCount(&count))
	require.GreaterOrEqual(t, count, int32(0))
}

func TestWrap(t *testing.T) {
	drv := requireDriver(t)

	tests := []struct {
		name string
		call string
		rc   cuResult
		want string // a regular expression: descriptions are the driver's
	}{
		{"invalid value", "cuInit", 1, `^cuInit: CUDA_ERROR_INVALID_VALUE: .+$`},
		{"out of memory", "cuMemAlloc_v2", 2, `^cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY: .+$`},
		{"no device", "cuDeviceGet", 100, `^cuDeviceGet: CUDA_ERROR_NO_DEVICE: .+$`},
		{"not a result of the driver", "cuLaunchKernel", 123456, `^cuLaunchKernel: cuda error 123456$`},
		{"negative", "cuLaunchKernel", -7, `^cuLaunchKernel: cuda error -7$`},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Regexp(t, test.want, drv.wrap(test.call, test.rc).Error())
		})
	}
}

func TestBindSymbol(t *testing.T) {
	library, err := openLibrary()
	if err != nil {
		t.Skipf("no cuda gpu: %v", err)
	}

	t.Run("bound", func(t *testing.T) {
		var getCount func(count *int32) cuResult

		require.NoError(t, bindSymbols(library, []symbol{{&getCount, "cuDeviceGetCount"}}))
		require.NotNil(t, getCount)
	})

	t.Run("missing symbol", func(t *testing.T) {
		var missing func() cuResult

		err := bindSymbols(library, []symbol{{&missing, "cuNoSuchEntryPoint"}})
		require.ErrorContains(t, err, "missing symbol cuNoSuchEntryPoint in the nvidia driver")
		require.Nil(t, missing)
	})

	t.Run("target is not a function", func(t *testing.T) {
		var number int

		err := bindSymbols(library, []symbol{{&number, "cuInit"}})
		require.ErrorContains(t, err, "failed to bind cuInit of the nvidia driver")
	})
}

func TestCString(t *testing.T) {
	tests := []struct {
		name   string
		buffer []byte
		want   string
	}{
		{"text", []byte("CUDA_ERROR_INVALID_VALUE\x00"), "CUDA_ERROR_INVALID_VALUE"},
		{"stops at the first terminator", []byte("out\x00of\x00"), "out"},
		{"empty", []byte{0}, ""},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.want, cString(&test.buffer[0]))
		})
	}

	require.Empty(t, cString(nil))
}
