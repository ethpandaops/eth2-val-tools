//go:build darwin && cgo

package metal

import (
	"context"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

func metalLog() logrus.FieldLogger {
	log := logrus.New()
	log.SetLevel(logrus.DebugLevel)

	return log
}

// metalDevices lists the Metal devices of the machine and skips the test when there
// is none (a virtual machine without a GPU).
func metalDevices(t *testing.T) []gpu.Device {
	t.Helper()

	provider := NewProvider(metalLog())
	require.NoError(t, provider.Available())

	devices, err := provider.Devices(t.Context())
	require.NoError(t, err)

	if len(devices) == 0 {
		t.Skip("no metal device")
	}

	return devices
}

func TestProvider(t *testing.T) {
	provider := NewProvider(metalLog())

	require.Equal(t, gpu.BackendMetal, provider.Backend())
	require.NoError(t, provider.Available())
	require.Equal(t, 10, DefaultSubtreeHeight)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	devices, err := provider.Devices(ctx)
	require.ErrorIs(t, err, context.Canceled)
	require.Empty(t, devices)
}

func TestDevices(t *testing.T) {
	devices := metalDevices(t)

	for index, device := range devices {
		info := device.Info()

		require.Equal(t, gpu.BackendMetal, info.Backend)
		require.Equal(t, index, info.Index)
		require.NotEmpty(t, info.Name)

		t.Logf("%s: %s, %d MiB", info.ID(), info.Name, info.Memory>>20)
	}

	// Listing twice gives the same devices: the index identifies a device.
	again := metalDevices(t)
	require.Len(t, again, len(devices))

	for index := range devices {
		require.Equal(t, devices[index].Info(), again[index].Info())
	}
}

func TestShaderSource(t *testing.T) {
	// SUBH is defined by the line Open prepends, not by the shader.
	require.NotContains(t, shaderSource, "#define")
	require.True(t, strings.HasPrefix(shaderSource, "#include <metal_stdlib>\n"))
	require.Contains(t, shaderSource, "uint lvl[SUBH][8];")
	require.Contains(t, shaderSource, "kernel void subtree(")
	require.Contains(t, shaderSource, "kernel void reduce(")
}

func TestConformance(t *testing.T) {
	for _, device := range metalDevices(t) {
		t.Run(device.Info().ID(), func(t *testing.T) {
			gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
				return device.Open(t.Context(), metalLog(),
					gpu.Options{SubtreeHeight: subtreeHeight})
			})
		})
	}
}

// Every device opens with the default subtree height, hashes a tree whose depth is
// that height (no level above the subtree) and one level more, and closes; all
// devices are open at the same time.
func TestOpenAllDevices(t *testing.T) {
	devices := metalDevices(t)
	workers := make([]gpu.Worker, 0, len(devices))

	t.Cleanup(func() {
		for _, worker := range workers {
			_ = worker.Close()
		}
	})

	for _, device := range devices {
		worker, err := device.Open(t.Context(), metalLog(), gpu.Options{})
		require.NoError(t, err)
		require.NotNil(t, worker)

		workers = append(workers, worker)

		require.Equal(t, device.Info(), worker.Info())
		require.Equal(t, DefaultSubtreeHeight, worker.SubtreeHeight())
	}

	seed := lanesSeed(t)

	for _, worker := range workers {
		for _, depth := range []int{DefaultSubtreeHeight, DefaultSubtreeHeight + 1} {
			state, err := vrf.NewDeviceHasher(worker).TreeState(t.Context(), seed, depth)
			require.NoError(t, err)

			cpu, err := vrf.ComputeState(t.Context(), seed, depth)
			require.NoError(t, err)
			require.Equal(t, cpu, state)
		}
	}

	for _, worker := range workers {
		require.NoError(t, worker.Close())
	}
}

func TestOpenSubtreeHeight(t *testing.T) {
	device := metalDevices(t)[0]

	tests := []struct {
		name          string
		subtreeHeight int
		want          int
		wantErr       string
	}{
		{name: "default", subtreeHeight: 0, want: DefaultSubtreeHeight},
		{name: "smallest", subtreeHeight: 1, want: 1},
		{name: "largest", subtreeHeight: gpu.MaxSubtreeHeight, want: gpu.MaxSubtreeHeight},
		{
			name: "negative", subtreeHeight: -1,
			wantErr: "invalid gpu subtree height -1: must be between 1 and 16",
		},
		{
			name: "too large", subtreeHeight: gpu.MaxSubtreeHeight + 1,
			wantErr: "invalid gpu subtree height 17: must be between 1 and 16",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			worker, err := device.Open(t.Context(), metalLog(),
				gpu.Options{SubtreeHeight: test.subtreeHeight})
			if test.wantErr != "" {
				require.EqualError(t, err, test.wantErr)
				require.Nil(t, worker)

				return
			}

			require.NoError(t, err)
			require.Equal(t, test.want, worker.SubtreeHeight())
			require.NoError(t, worker.Close())
		})
	}
}

func TestOpenCancelled(t *testing.T) {
	device := metalDevices(t)[0]

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	worker, err := device.Open(ctx, metalLog(), gpu.Options{SubtreeHeight: 4})
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, worker)
}

func TestHashTreeDepth(t *testing.T) {
	device := metalDevices(t)[0]

	worker, err := device.Open(t.Context(), metalLog(), gpu.Options{SubtreeHeight: 4})
	require.NoError(t, err)

	t.Cleanup(func() { _ = worker.Close() })

	prefix := vrf.KernelPrefix(lanesSeed(t))

	tests := []struct {
		name    string
		depth   int
		wantErr string
	}{
		{name: "zero", depth: 0, wantErr: "invalid tree depth 0"},
		{
			name: "below the subtree height", depth: 3,
			wantErr: "invalid gpu subtree height 4: must be between 1 and 3",
		},
		{
			name: "too deep", depth: 4 + maxTopLevels + 1,
			wantErr: "invalid tree depth 37: metal hashes at most 32 levels above subtrees of height 4",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result, err := worker.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: test.depth})
			require.EqualError(t, err, test.wantErr)
			require.Nil(t, result)
		})
	}

	// The worker hashes correctly after the rejected jobs.
	state, err := vrf.NewDeviceHasher(worker).TreeState(t.Context(), lanesSeed(t), 6)
	require.NoError(t, err)

	cpu, err := vrf.ComputeState(t.Context(), lanesSeed(t), 6)
	require.NoError(t, err)
	require.Equal(t, cpu, state)
}

func TestClose(t *testing.T) {
	device := metalDevices(t)[0]

	worker, err := device.Open(t.Context(), metalLog(), gpu.Options{SubtreeHeight: 4})
	require.NoError(t, err)

	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(lanesSeed(t)), Depth: 5}

	result, err := worker.HashTree(t.Context(), job)
	require.NoError(t, err)
	require.NotNil(t, result)

	require.NoError(t, worker.Close())
	require.NoError(t, worker.Close(), "Close is idempotent")

	result, err = worker.HashTree(t.Context(), job)
	require.ErrorIs(t, err, errClosed)
	require.Nil(t, result)

	// A worker that was never used closes as well.
	unused, err := device.Open(t.Context(), metalLog(), gpu.Options{SubtreeHeight: 4})
	require.NoError(t, err)
	require.NoError(t, unused.Close())
}
