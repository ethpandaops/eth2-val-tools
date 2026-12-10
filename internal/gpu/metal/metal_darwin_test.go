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
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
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
	require.Contains(t, shaderSource, "uint lvl[SUBH][10];")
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

// requireKey hashes the key of seed over slots on worker, through the verifying device
// hasher, and compares it with the one the CPU computes.
func requireKey(t *testing.T, worker gpu.Worker, seed [32]byte, slots pq.Range) {
	t.Helper()

	// The hasher is not closed: that would close the worker.
	got, err := vrf.NewDeviceHasher(worker).Key(t.Context(), seed, slots)
	require.NoError(t, err)

	want, err := vrf.ComputeKey(t.Context(), seed, slots)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

// Every device opens with the default subtree height, hashes a key whose cached layer
// is at that height (no level above the subtrees) and one a level above, and closes;
// all devices are open at the same time.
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
		for _, last := range []uint32{1<<(2*DefaultSubtreeHeight) - 1, 1<<(2*DefaultSubtreeHeight+2) - 1} {
			requireKey(t, worker, seed, pq.Range{Last: last})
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
		{name: "smallest", subtreeHeight: gpu.MinSubtreeHeight, want: gpu.MinSubtreeHeight},
		{name: "largest", subtreeHeight: gpu.MaxSubtreeHeight, want: gpu.MaxSubtreeHeight},
		{
			name: "negative", subtreeHeight: -1,
			wantErr: "invalid gpu subtree height -1: must be between 10 and 16",
		},
		{
			name: "too large", subtreeHeight: gpu.MaxSubtreeHeight + 1,
			wantErr: "invalid gpu subtree height 17: must be between 10 and 16",
		},
		{
			name: "too small", subtreeHeight: gpu.MinSubtreeHeight - 1,
			wantErr: "invalid gpu subtree height 9: must be between 10 and 16",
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

	worker, err := device.Open(ctx, metalLog(), gpu.Options{})
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, worker)
}

func TestHashTreeRejects(t *testing.T) {
	device := metalDevices(t)[0]

	worker, err := device.Open(t.Context(), metalLog(), gpu.Options{SubtreeHeight: 11})
	require.NoError(t, err)

	t.Cleanup(func() { _ = worker.Close() })

	prefix := vrf.KernelPrefix(lanesSeed(t))

	tests := []struct {
		name    string
		job     gpu.TreeJob
		wantErr string
	}{
		{
			name: "layer below the subtrees", job: gpu.TreeJob{Height: 10, Count: 1},
			wantErr: "invalid layer height 10: must be between the subtree height 11 and 32",
		},
		{
			name: "layer above the tree", job: gpu.TreeJob{Height: 33, Count: 1},
			wantErr: "invalid layer height 33: must be between the subtree height 11 and 32",
		},
		{
			name: "no nodes", job: gpu.TreeJob{Height: 12},
			wantErr: "invalid nodes: 0 from node 0 on, the layer at height 12 has 1048576",
		},
		{
			name:    "nodes past the end of the layer",
			job:     gpu.TreeJob{Height: 12, First: 1<<20 - 1, Count: 2},
			wantErr: "invalid nodes: 2 from node 1048575 on, the layer at height 12 has 1048576",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			test.job.Prefix = prefix

			result, err := worker.HashTree(t.Context(), test.job)
			require.EqualError(t, err, test.wantErr)
			require.Nil(t, result)
		})
	}

	// The worker hashes correctly after the rejected jobs.
	requireKey(t, worker, lanesSeed(t), pq.Range{First: 12345, Last: 1<<22 + 12345})
}

func TestClose(t *testing.T) {
	device := metalDevices(t)[0]

	worker, err := device.Open(t.Context(), metalLog(), gpu.Options{})
	require.NoError(t, err)

	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(lanesSeed(t)), Height: 11, First: 4, Count: 3}

	result, err := worker.HashTree(t.Context(), job)
	require.NoError(t, err)
	require.NotNil(t, result)

	require.NoError(t, worker.Close())
	require.NoError(t, worker.Close(), "Close is idempotent")

	result, err = worker.HashTree(t.Context(), job)
	require.ErrorIs(t, err, errClosed)
	require.Nil(t, result)

	// A worker that was never used closes as well.
	unused, err := device.Open(t.Context(), metalLog(), gpu.Options{})
	require.NoError(t, err)
	require.NoError(t, unused.Close())
}
