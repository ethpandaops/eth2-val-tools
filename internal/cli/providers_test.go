package cli

import (
	"io"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

func TestBackendOrder(t *testing.T) {
	assert.Equal(t,
		[]gpu.Backend{gpu.BackendMetal, gpu.BackendCUDA, gpu.BackendOpenCL}, backendOrder())
}

// TestNewRootUsesTheBackends checks that an invocation gets its devices from
// newRegistry unless a test replaces the hook.
func TestNewRootUsesTheBackends(t *testing.T) {
	r := newRoot(io.Discard)

	require.NotNil(t, r.registry)
	assert.Equal(t, reflect.ValueOf(newRegistry).Pointer(), reflect.ValueOf(r.registry).Pointer())
	assert.NotNil(t, r.gpuRegistry())
}

// TestNewRegistry runs against the backends of this build and the GPUs of this
// machine, whatever they are: it enumerates devices and opens none.
func TestNewRegistry(t *testing.T) {
	log, hook := logrustest.NewNullLogger()
	registry := newRegistry(log)
	ctx := t.Context()

	t.Run("knows the three backends", func(t *testing.T) {
		for _, backend := range backendOrder() {
			devices, err := registry.Resolve(ctx, string(backend))
			if err != nil {
				// Not "unknown gpu": the backend is registered and says why it has no device.
				assert.True(t, strings.HasPrefix(err.Error(), "no "+string(backend)+" gpu: "), err)

				continue
			}

			require.NotEmpty(t, devices, backend)

			for _, device := range devices {
				assert.Equal(t, backend, device.Info().Backend)
			}
		}

		_, err := registry.Resolve(ctx, "vulkan")
		assert.EqualError(t, err, `unknown gpu "vulkan"`)
	})

	t.Run("lists the backends in order", func(t *testing.T) {
		devices, unavailable := registry.List(ctx)
		order := backendOrder()

		backends := make([]int, 0, len(devices))

		for _, device := range devices {
			rank := slices.Index(order, device.Info().Backend)
			require.GreaterOrEqual(t, rank, 0, device.Info().ID())

			backends = append(backends, rank)
		}

		assert.True(t, slices.IsSorted(backends), "devices in the order metal, cuda, opencl")

		for backend, reason := range unavailable {
			assert.Contains(t, order, backend)
			assert.Error(t, reason)
		}

		if runtime.GOOS != "darwin" {
			assert.Error(t, unavailable[gpu.BackendMetal], "metal exists on macOS only")
		}
	})

	t.Run("auto prefers metal, then cuda, then opencl", func(t *testing.T) {
		hook.Reset()

		devices, err := registry.Resolve(ctx, "auto")
		require.NoError(t, err)

		// The registry logs every backend it passes over, in the order it asks them.
		order := backendOrder()
		skipped := 0

		for _, entry := range hook.AllEntries() {
			if !strings.HasPrefix(entry.Message, "no ") {
				continue
			}

			require.Less(t, skipped, len(order))
			assert.True(t,
				strings.HasPrefix(entry.Message, "no "+string(order[skipped])+" gpu: "),
				entry.Message)

			skipped++
		}

		if len(devices) == 0 {
			assert.Equal(t, len(order), skipped, "no backend has a device")

			return
		}

		require.Less(t, skipped, len(order))

		for _, device := range devices {
			assert.Equal(t, order[skipped], device.Info().Backend)
		}
	})
}
