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
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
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

// TestReferenceWorker checks the result against the definition of its nodes, node by
// node, without the reduction the worker itself uses.
func TestReferenceWorker(t *testing.T) {
	ctx := t.Context()
	seed := testSeed(t)

	tests := []struct {
		name          string
		subtreeHeight int
		height        int
		first         uint64
		count         int
	}{
		{"the subtrees are the nodes", 10, 10, 1<<22 - 2, 2},
		{"one level", 10, 11, 5, 3},
		{"default height", gputest.DefaultSubtreeHeight, 13, 100, 2},
		{"tall subtrees", 12, 14, 1<<18 - 1, 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			worker := gputest.NewReferenceWorker(referenceInfo, tt.subtreeHeight)

			assert.Equal(t, referenceInfo, worker.Info())
			assert.Equal(t, tt.subtreeHeight, worker.SubtreeHeight())

			result, err := worker.HashTree(ctx, gpu.TreeJob{
				Prefix: vrf.KernelPrefix(seed),
				Height: tt.height,
				First:  tt.first,
				Count:  tt.count,
			})
			require.NoError(t, err)
			require.Len(t, result.Nodes, tt.count)

			for i, node := range result.Nodes {
				want, err := vrf.Subtree(seed, tt.height, tt.first+uint64(i))
				require.NoError(t, err)
				assert.Equal(t, want, node, "node %d", i)
			}

			require.NoError(t, worker.Close())
		})
	}
}

func TestReferenceWorkerErrors(t *testing.T) {
	seed := testSeed(t)
	prefix := vrf.KernelPrefix(seed)
	job := func(prefix [7]uint64) gpu.TreeJob {
		return gpu.TreeJob{Prefix: prefix, Height: 11, Count: 1}
	}

	otherDomain := prefix
	otherDomain[0] ^= 1

	otherBatch := prefix
	otherBatch[5] ^= 1 << 16

	noPadding := prefix
	noPadding[6] = 0

	const notTheBlock = "not the VRF_SECRET block of secret batch 0"

	tests := []struct {
		name          string
		subtreeHeight int
		job           gpu.TreeJob
		wantErr       string
	}{
		{"no subtree height", 0, job(prefix), "invalid gpu subtree height 0"},
		{"subtree above the kernel stack", 17, job(prefix), "invalid gpu subtree height 17"},
		{"subtree above the layer", 12, job(prefix), "invalid layer height 11"},
		{"no nodes", 10, gpu.TreeJob{Prefix: prefix, Height: 11}, "invalid nodes"},
		{"other domain", 10, job(otherDomain), notTheBlock},
		{"other batch", 10, job(otherBatch), notTheBlock},
		{"no padding", 10, job(noPadding), notTheBlock},
		{"no prefix", 10, job([7]uint64{}), notTheBlock},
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

		worker := gputest.NewReferenceWorker(referenceInfo, 10)

		result, err := worker.HashTree(ctx, job(prefix))
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, result)
	})

	t.Run("closed", func(t *testing.T) {
		worker := gputest.NewReferenceWorker(referenceInfo, 10)
		require.NoError(t, worker.Close())
		require.NoError(t, worker.Close())

		result, err := worker.HashTree(t.Context(), job(prefix))
		require.ErrorContains(t, err, "closed")
		assert.Nil(t, result)
	})
}

func TestReferenceWorkerConcurrent(t *testing.T) {
	ctx := t.Context()
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed(t)), Height: 12, First: 3, Count: 2}
	worker := gputest.NewReferenceWorker(referenceInfo, 10)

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

// TestReferenceWorkerXMSS checks the nodes of a leanXMSS job against the tree of the
// key, node by node.
func TestReferenceWorkerXMSS(t *testing.T) {
	ctx := t.Context()
	leaves := pq.Range{First: 1000, Last: 5000}

	tree, err := xmss.NewTree(testSeed(t), leaves)
	require.NoError(t, err)

	worker := gputest.NewReferenceWorker(referenceInfo, 10)
	job := gpu.XMSSJob{Key: tree.KernelKey(), First: 1, Count: 3}

	result, err := worker.HashXMSS(ctx, job)
	require.NoError(t, err)
	require.Len(t, result.Nodes, 3)

	// The nodes 1 to 3 have all their leaves in the range: they are the key's.
	for i, node := range result.Nodes {
		want, err := tree.Node(xmss.CacheLevel, 1+uint32(i))
		require.NoError(t, err)
		assert.Equal(t, want, node, "node %d", i)
	}

	_, err = worker.HashXMSS(ctx, gpu.XMSSJob{Key: tree.KernelKey()})
	require.ErrorContains(t, err, "invalid number of leanXMSS nodes 0")

	cancelled, cancel := context.WithCancel(ctx)
	cancel()

	_, err = worker.HashXMSS(cancelled, job)
	require.ErrorIs(t, err, context.Canceled)

	require.NoError(t, worker.Close())

	_, err = worker.HashXMSS(ctx, job)
	require.ErrorContains(t, err, "closed")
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
		{name: "explicit", opts: gpu.Options{SubtreeHeight: 12}, wantHeight: 12},
		{name: "largest", opts: gpu.Options{SubtreeHeight: 16}, wantHeight: 16},
		{name: "too large", opts: gpu.Options{SubtreeHeight: 17}, wantErr: "invalid gpu subtree height 17"},
		{name: "too small", opts: gpu.Options{SubtreeHeight: 9}, wantErr: "invalid gpu subtree height 9"},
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
