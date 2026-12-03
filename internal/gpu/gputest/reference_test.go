package gputest_test

import (
	"context"
	"encoding/hex"
	"errors"
	"sync"
	"testing"

	logtest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

var referenceInfo = gpu.Info{
	Backend: gpu.BackendOpenCL,
	Index:   2,
	Name:    "Reference",
	Vendor:  "ethPandaOps",
	Memory:  1 << 30,
}

func testSeed(t *testing.T) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString("daf88216f203768b2b7f5ad1f660622ceed2a74e2d39c80adba2319fb494b341")
	require.NoError(t, err)

	return [32]byte(raw)
}

// TestReferenceWorker checks the result against the definition of its fields, node
// by node, without the reduction the worker itself uses.
func TestReferenceWorker(t *testing.T) {
	ctx := t.Context()
	seed := testSeed(t)

	tests := []struct {
		name          string
		subtreeHeight int
		depth         int
	}{
		{"the subtree is the tree", 5, 5},
		{"one level", 4, 5},
		{"leaf pairs", 1, 6},
		{"default height", gputest.DefaultSubtreeHeight, 12},
		{"tall subtrees", 10, 12},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			worker := gputest.NewReferenceWorker(referenceInfo, tt.subtreeHeight)

			assert.Equal(t, referenceInfo, worker.Info())
			assert.Equal(t, tt.subtreeHeight, worker.SubtreeHeight())

			result, err := worker.HashTree(ctx, gpu.TreeJob{
				Prefix: vrf.KernelPrefix(seed),
				Depth:  tt.depth,
			})
			require.NoError(t, err)

			first, err := vrf.Node(ctx, seed, tt.subtreeHeight, 0)
			require.NoError(t, err)
			assert.Equal(t, first, result.FirstSubtree)

			require.Len(t, result.Siblings, tt.depth-tt.subtreeHeight)

			for k, sibling := range result.Siblings {
				want, err := vrf.Node(ctx, seed, tt.subtreeHeight+k, 1)
				require.NoError(t, err)
				assert.Equal(t, want, sibling, "sibling %d", k)
			}

			root, err := vrf.Node(ctx, seed, tt.depth, 0)
			require.NoError(t, err)
			assert.Equal(t, root, result.Root)

			require.NoError(t, worker.Close())
		})
	}
}

func TestReferenceWorkerErrors(t *testing.T) {
	seed := testSeed(t)
	prefix := vrf.KernelPrefix(seed)

	otherDomain := prefix
	otherDomain[0] ^= 1

	otherIndex := prefix
	otherIndex[5] ^= 1 << 16

	noPadding := prefix
	noPadding[6] = 0

	tests := []struct {
		name          string
		subtreeHeight int
		job           gpu.TreeJob
		wantErr       string
	}{
		{"no subtree height", 0, gpu.TreeJob{Prefix: prefix, Depth: 8}, "invalid gpu subtree height 0"},
		{"subtree above the kernel stack", 17, gpu.TreeJob{Prefix: prefix, Depth: 20}, "invalid gpu subtree height 17"},
		{"subtree above the tree", 4, gpu.TreeJob{Prefix: prefix, Depth: 3}, "invalid gpu subtree height 4"},
		{"no depth", 4, gpu.TreeJob{Prefix: prefix}, "invalid tree depth 0"},
		{"too deep", 16, gpu.TreeJob{Prefix: prefix, Depth: 32}, "deeper than a VRF tree"},
		{"other domain", 4, gpu.TreeJob{Prefix: otherDomain, Depth: 8}, "not the VRF_SECRET block of leaf 0"},
		{"other leaf index", 4, gpu.TreeJob{Prefix: otherIndex, Depth: 8}, "not the VRF_SECRET block of leaf 0"},
		{"no padding", 4, gpu.TreeJob{Prefix: noPadding, Depth: 8}, "not the VRF_SECRET block of leaf 0"},
		{"no prefix", 4, gpu.TreeJob{Depth: 8}, "not the VRF_SECRET block of leaf 0"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			worker := gputest.NewReferenceWorker(referenceInfo, tt.subtreeHeight)

			result, err := worker.HashTree(t.Context(), tt.job)
			require.ErrorContains(t, err, tt.wantErr)
			assert.Nil(t, result)
		})
	}

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		worker := gputest.NewReferenceWorker(referenceInfo, 4)

		result, err := worker.HashTree(ctx, gpu.TreeJob{Prefix: prefix, Depth: 8})
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, result)
	})

	t.Run("closed", func(t *testing.T) {
		worker := gputest.NewReferenceWorker(referenceInfo, 4)
		require.NoError(t, worker.Close())
		require.NoError(t, worker.Close())

		result, err := worker.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: 8})
		require.ErrorContains(t, err, "closed")
		assert.Nil(t, result)
	})
}

func TestReferenceWorkerConcurrent(t *testing.T) {
	ctx := t.Context()
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed(t)), Depth: 10}
	worker := gputest.NewReferenceWorker(referenceInfo, 4)

	want, err := worker.HashTree(ctx, job)
	require.NoError(t, err)

	const callers = 8

	var wg sync.WaitGroup

	results := make([]*gpu.TreeResult, callers)
	errs := make([]error, callers)

	for i := range callers {
		wg.Go(func() {
			results[i], errs[i] = worker.HashTree(ctx, job)
		})
	}

	wg.Wait()

	for i := range callers {
		require.NoError(t, errs[i])
		assert.Equal(t, want, results[i])
	}

	require.NoError(t, worker.Close())
}

func TestReferenceDevice(t *testing.T) {
	log, _ := logtest.NewNullLogger()
	device := gputest.NewReferenceDevice(referenceInfo)

	assert.Equal(t, referenceInfo, device.Info())
	assert.Equal(t, "opencl:2", device.Info().ID())

	tests := []struct {
		name       string
		opts       gpu.Options
		wantHeight int
		wantErr    string
	}{
		{name: "default", wantHeight: gputest.DefaultSubtreeHeight},
		{name: "explicit", opts: gpu.Options{SubtreeHeight: 9}, wantHeight: 9},
		{name: "largest", opts: gpu.Options{SubtreeHeight: 16}, wantHeight: 16},
		{name: "too large", opts: gpu.Options{SubtreeHeight: 17}, wantErr: "invalid gpu subtree height 17"},
		{name: "negative", opts: gpu.Options{SubtreeHeight: -1}, wantErr: "invalid gpu subtree height -1"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			worker, err := device.Open(t.Context(), log, tt.opts)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				assert.Nil(t, worker)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, referenceInfo, worker.Info())
			assert.Equal(t, tt.wantHeight, worker.SubtreeHeight())
			require.NoError(t, worker.Close())
		})
	}

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		worker, err := device.Open(ctx, log, gpu.Options{})
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, worker)
	})
}

func TestReferenceProvider(t *testing.T) {
	first := gputest.NewReferenceDevice(gpu.Info{Backend: gpu.BackendMetal, Index: 0})
	second := gputest.NewReferenceDevice(gpu.Info{Backend: gpu.BackendMetal, Index: 1})

	t.Run("available", func(t *testing.T) {
		provider := gputest.NewReferenceProvider(gpu.BackendMetal, nil, first, second)

		assert.Equal(t, gpu.BackendMetal, provider.Backend())
		require.NoError(t, provider.Available())

		devices, err := provider.Devices(t.Context())
		require.NoError(t, err)
		assert.Equal(t, []gpu.Device{first, second}, devices)

		// The caller owns the slice it gets.
		devices[0] = second

		devices, err = provider.Devices(t.Context())
		require.NoError(t, err)
		assert.Equal(t, []gpu.Device{first, second}, devices)
	})

	t.Run("without devices", func(t *testing.T) {
		provider := gputest.NewReferenceProvider(gpu.BackendCUDA, nil)

		require.NoError(t, provider.Available())

		devices, err := provider.Devices(t.Context())
		require.NoError(t, err)
		assert.Empty(t, devices)
	})

	t.Run("unavailable", func(t *testing.T) {
		reason := errors.New("no nvidia driver: libcuda.so.1 not found")
		provider := gputest.NewReferenceProvider(gpu.BackendCUDA, reason, first)

		assert.Equal(t, gpu.BackendCUDA, provider.Backend())
		require.ErrorIs(t, provider.Available(), reason)

		devices, err := provider.Devices(t.Context())
		require.ErrorIs(t, err, reason)
		assert.Nil(t, devices)
	})

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := gputest.NewReferenceProvider(gpu.BackendMetal, nil, first).Devices(ctx)
		require.ErrorIs(t, err, context.Canceled)
	})
}
