//go:build cgo

package hostkernel

import (
	"context"
	"crypto/sha256"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

func TestConformance(t *testing.T) {
	gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
		return NewWorker(subtreeHeight), nil
	})
}

func TestInfo(t *testing.T) {
	worker := NewWorker(5)

	require.Equal(t, gpu.Info{Backend: gpu.BackendCUDA, Name: "cuda kernel on the host"},
		worker.Info())
	require.Equal(t, "cuda:0", worker.Info().ID())
	require.Equal(t, 5, worker.SubtreeHeight())
	require.NoError(t, worker.Close())
}

// TestSubtreeHeights runs the kernel at both ends of the subtree heights it accepts, with
// and without reduce passes above the subtrees.
func TestSubtreeHeights(t *testing.T) {
	tests := []struct {
		subtreeHeight int
		depth         int
	}{
		{1, 1},
		{1, 2},
		{1, 8},
		{3, 5}, // 4 subtrees: fewer than the parts a tree is split into
		{6, 6},
		{6, 13},
		{gpu.MaxSubtreeHeight, gpu.MaxSubtreeHeight},
	}

	for _, test := range tests {
		t.Run(fmt.Sprintf("height %d depth %d", test.subtreeHeight, test.depth), func(t *testing.T) {
			seed := sha256.Sum256([]byte("subtree heights"))
			worker := NewWorker(test.subtreeHeight)

			got, err := vrf.NewDeviceHasher(worker).TreeState(t.Context(), seed, test.depth)
			require.NoError(t, err)

			want, err := vrf.ComputeState(t.Context(), seed, test.depth)
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

func TestHashTreeRejects(t *testing.T) {
	prefix := vrf.KernelPrefix(sha256.Sum256([]byte("rejects")))

	tests := []struct {
		name          string
		subtreeHeight int
		depth         int
		want          string
	}{
		{"subtree height 0", 0, 8, "invalid gpu subtree height 0"},
		{"subtree height 17", gpu.MaxSubtreeHeight + 1, 20, "invalid gpu subtree height 17"},
		{"subtree height above the depth", 6, 5, "invalid gpu subtree height 6"},
		{"depth 0", 4, 0, "invalid tree depth 0"},
		{"too deep for a cpu", 4, 25, "invalid tree depth 25"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result, err := NewWorker(test.subtreeHeight).HashTree(t.Context(),
				gpu.TreeJob{Prefix: prefix, Depth: test.depth})
			require.ErrorContains(t, err, test.want)
			require.Nil(t, result)
		})
	}
}

func TestClose(t *testing.T) {
	worker := NewWorker(4)
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(sha256.Sum256([]byte("close"))), Depth: 6}

	_, err := worker.HashTree(t.Context(), job)
	require.NoError(t, err)

	require.NoError(t, worker.Close())
	require.NoError(t, worker.Close())

	result, err := worker.HashTree(t.Context(), job)
	require.ErrorIs(t, err, errClosed)
	require.Nil(t, result)

	// A cancelled context wins over the closed worker, as on every backend.
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, err = worker.HashTree(ctx, job)
	require.ErrorIs(t, err, context.Canceled)
}

func TestConcurrentHashTree(t *testing.T) {
	const callers = 6

	worker := NewWorker(3)
	reference := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight())

	results := make([]*gpu.TreeResult, callers)
	errs := make([]error, callers)
	jobs := make([]gpu.TreeJob, callers)

	var wg sync.WaitGroup

	for i := range callers {
		jobs[i] = gpu.TreeJob{
			Prefix: vrf.KernelPrefix(sha256.Sum256(fmt.Appendf(nil, "concurrent %d", i))),
			Depth:  5 + i,
		}

		wg.Go(func() {
			results[i], errs[i] = worker.HashTree(t.Context(), jobs[i])
		})
	}

	wg.Wait()

	for i := range callers {
		require.NoError(t, errs[i])

		want, err := reference.HashTree(t.Context(), jobs[i])
		require.NoError(t, err)
		require.Equal(t, want, results[i], "caller %d", i)
	}
}
