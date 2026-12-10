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
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

func TestConformance(t *testing.T) {
	gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
		return NewWorker(subtreeHeight), nil
	})
}

func TestInfo(t *testing.T) {
	worker := NewWorker(11)

	require.Equal(t, gpu.Info{Backend: gpu.BackendCUDA, Name: "cuda kernel on the host"},
		worker.Info())
	require.Equal(t, "cuda:0", worker.Info().ID())
	require.Equal(t, 11, worker.SubtreeHeight())
	require.NoError(t, worker.Close())
}

// TestSubtreeHeights runs the kernel at both ends of the subtree heights it accepts, with
// and without reduce passes above the subtrees.
func TestSubtreeHeights(t *testing.T) {
	tests := []struct {
		subtreeHeight int
		height        int
		first         uint64
		count         int
	}{
		{gpu.MinSubtreeHeight, gpu.MinSubtreeHeight, 1<<22 - 1, 1},
		{gpu.MinSubtreeHeight, gpu.MinSubtreeHeight + 3, 77, 5}, // 40 subtrees in 8 parts of 5
		{gpu.MinSubtreeHeight, gpu.MinSubtreeHeight + 1, 3, 3},  // fewer subtrees than parts
		{13, 13, 1 << 18, 3},
		{13, 15, 1<<17 - 2, 2},
		{gpu.MaxSubtreeHeight, gpu.MaxSubtreeHeight, 1<<16 - 1, 1},
		{gpu.MaxSubtreeHeight, gpu.MaxSubtreeHeight + 1, 0, 1},
	}

	for _, test := range tests {
		name := fmt.Sprintf("subtrees %d height %d nodes %d+%d",
			test.subtreeHeight, test.height, test.first, test.count)

		t.Run(name, func(t *testing.T) {
			worker := NewWorker(test.subtreeHeight)
			job := gpu.TreeJob{
				Prefix: vrf.KernelPrefix(sha256.Sum256([]byte("subtree heights"))),
				Height: test.height,
				First:  test.first,
				Count:  test.count,
			}

			got, err := worker.HashTree(t.Context(), job)
			require.NoError(t, err)

			want, err := gputest.NewReferenceWorker(worker.Info(), test.subtreeHeight).
				HashTree(t.Context(), job)
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

// TestKeys hashes keys with a device hasher on the kernel: over a range of whole nodes of
// the cached layer, and over ranges that end inside a node at one end or at both.
func TestKeys(t *testing.T) {
	tests := []struct {
		subtreeHeight int
		slots         pq.Range
	}{
		{gpu.MinSubtreeHeight, pq.Range{First: 0, Last: 1<<19 - 1}},
		{gpu.MinSubtreeHeight, pq.Range{First: 4096, Last: 1<<19 + 77}},
		{gpu.MinSubtreeHeight, pq.Range{First: 1<<20 + 5, Last: 1<<20 + 1<<19 + 4}},
		{11, pq.Range{First: 1 << 23, Last: 1<<23 + 1<<21 - 1}},
	}

	for _, test := range tests {
		t.Run(fmt.Sprintf("height %d slots %s", test.subtreeHeight, test.slots), func(t *testing.T) {
			seed := sha256.Sum256([]byte("keys"))
			worker := &countingWorker{Worker: NewWorker(test.subtreeHeight)}

			got, err := vrf.NewDeviceHasher(worker).Key(t.Context(), seed, test.slots)
			require.NoError(t, err)
			require.Equal(t, 1, worker.jobs, "the key was not hashed by the kernel")

			want, err := vrf.ComputeKey(t.Context(), seed, test.slots)
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

// countingWorker counts the jobs of the worker it wraps.
type countingWorker struct {
	gpu.Worker
	jobs int
}

func (w *countingWorker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	w.jobs++

	return w.Worker.HashTree(ctx, job)
}

func TestHashTreeRejects(t *testing.T) {
	prefix := vrf.KernelPrefix(sha256.Sum256([]byte("rejects")))

	tests := []struct {
		name          string
		subtreeHeight int
		job           gpu.TreeJob
		want          string
	}{
		{"subtree height 9", gpu.MinSubtreeHeight - 1, gpu.TreeJob{Height: 12, Count: 1},
			"invalid gpu subtree height 9"},
		{"subtree height 17", gpu.MaxSubtreeHeight + 1, gpu.TreeJob{Height: 20, Count: 1},
			"invalid gpu subtree height 17"},
		{"layer below the subtrees", 12, gpu.TreeJob{Height: 11, Count: 1},
			"invalid layer height 11"},
		{"layer above the tree", 10, gpu.TreeJob{Height: 33, Count: 1},
			"invalid layer height 33"},
		{"no nodes", 10, gpu.TreeJob{Height: 12}, "invalid nodes"},
		{"nodes past the end of the layer", 10, gpu.TreeJob{Height: 12, First: 1<<20 - 1, Count: 2},
			"invalid nodes"},
		{"too many subtrees for a cpu", 10, gpu.TreeJob{Height: 16, Count: 128},
			"the host kernel hashes up to 4096 subtrees"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			test.job.Prefix = prefix

			result, err := NewWorker(test.subtreeHeight).HashTree(t.Context(), test.job)
			require.ErrorContains(t, err, test.want)
			require.Nil(t, result)
		})
	}
}

func TestClose(t *testing.T) {
	worker := NewWorker(gpu.MinSubtreeHeight)
	job := gpu.TreeJob{
		Prefix: vrf.KernelPrefix(sha256.Sum256([]byte("close"))),
		Height: 12,
		Count:  1,
	}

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

	worker := NewWorker(gpu.MinSubtreeHeight)
	reference := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight())

	results := make([]*gpu.TreeResult, callers)
	errs := make([]error, callers)
	jobs := make([]gpu.TreeJob, callers)

	var wg sync.WaitGroup

	for i := range callers {
		jobs[i] = gpu.TreeJob{
			Prefix: vrf.KernelPrefix(sha256.Sum256(fmt.Appendf(nil, "concurrent %d", i))),
			Height: gpu.MinSubtreeHeight + i%3,
			First:  uint64(1000 * i),
			Count:  1 + i,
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
