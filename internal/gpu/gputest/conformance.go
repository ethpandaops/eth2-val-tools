package gputest

import (
	"context"
	"encoding/hex"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// conformanceSubtreeHeight is the subtree height the suite opens workers with.
	conformanceSubtreeHeight = gpu.MinSubtreeHeight
	// conformanceCancelTimeout bounds a HashTree call with a cancelled context.
	conformanceCancelTimeout = 10 * time.Second

	conformanceSeed      = "daf88216f203768b2b7f5ad1f660622ceed2a74e2d39c80adba2319fb494b341"
	conformanceOtherSeed = "543fc5a4d86e79a434e9741770f7ee17c25bdc31be8d61436d7f9836538b03df"
)

// conformanceJobs are layers of every shape: the subtrees themselves and layers above
// them, at the start, in the middle and at the end of the tree, with a number of nodes
// that is and is not a power of two.
var conformanceJobs = []struct {
	height int
	first  uint64
	count  int
}{
	{conformanceSubtreeHeight, 0, 1},
	{conformanceSubtreeHeight, 5, 3},
	{conformanceSubtreeHeight + 1, 0, 8},
	{conformanceSubtreeHeight + 2, 1<<20 - 5, 5},
	{conformanceSubtreeHeight + 4, 1<<18 - 2, 2},
	{conformanceSubtreeHeight + 6, 1<<16 - 1, 1},
}

// conformanceRanges are ranges of slots whose key a device hasher hashes on the worker:
// a range of whole nodes of its layer, a range that ends inside nodes at both ends, and
// the end of the tree.
var conformanceRanges = []pq.Range{
	{First: 0, Last: 1<<19 - 1},
	{First: 1<<20 + 12345, Last: 1<<20 + 1<<19 + 54321},
	{First: math.MaxUint32 - 1<<19 + 1, Last: math.MaxUint32},
}

// conformanceXMSSJobs are leanXMSS jobs at the start, in the middle and at the end of
// the tree of a key over all leaves, and of a key over a range, whose public parameter
// is another.
var conformanceXMSSJobs = []struct {
	leaves pq.Range
	first  uint32
	count  int
}{
	{pq.FullRange, 0, 1},
	{pq.FullRange, 0x2a5c37, 3},
	{pq.FullRange, 1<<22 - 2, 2},
	{pq.Range{First: 5000, Last: 1 << 20}, 5, 4},
}

// RunConformance is the test suite every backend runs against its worker. open is
// called once, with the subtree height the worker must use. The suite requires that
//
//   - the nodes of a job equal the reference worker's, for layers of several heights
//     and places on one worker;
//   - the key the device hasher derives from the worker equals the CPU's;
//   - the nodes of a leanXMSS job equal the reference worker's, and the key a device
//     builder builds on the worker equals the CPU's;
//   - a further job with another seed and fewer nodes succeeds (buffer reuse);
//   - a cancelled context returns promptly with context.Canceled, and the worker
//     hashes correctly afterwards;
//   - Close succeeds.
func RunConformance(t *testing.T, open func(subtreeHeight int) (gpu.Worker, error)) {
	t.Helper()

	worker, err := open(conformanceSubtreeHeight)
	require.NoError(t, err, "failed to open the worker")
	require.NotNil(t, worker)

	closed := false

	t.Cleanup(func() {
		if !closed {
			_ = worker.Close()
		}
	})

	require.Equal(t, conformanceSubtreeHeight, worker.SubtreeHeight())

	seed := conformanceBytes32(t, conformanceSeed)
	otherSeed := conformanceBytes32(t, conformanceOtherSeed)

	for _, job := range conformanceJobs {
		t.Run(fmt.Sprintf("height %d nodes %d+%d", job.height, job.first, job.count),
			func(t *testing.T) {
				requireNodes(t, worker, seed, job.height, job.first, job.count)
			})
	}

	for _, slots := range conformanceRanges {
		t.Run("slots "+slots.String(), func(t *testing.T) {
			requireKey(t, worker, seed, slots)
		})
	}

	for _, job := range conformanceXMSSJobs {
		t.Run(fmt.Sprintf("xmss leaves %s nodes %d+%d", job.leaves, job.first, job.count),
			func(t *testing.T) {
				requireXMSSNodes(t, worker, seed, job.leaves, job.first, job.count)
			})
	}

	t.Run("xmss key", func(t *testing.T) {
		// Two whole nodes for the worker between two the range cuts.
		leaves := pq.Range{First: 1000, Last: 3100}

		key, err := xmss.BuildKey(t.Context(), xmss.NewDeviceBuilder(worker), seed, leaves)
		require.NoError(t, err)

		cpu, err := xmss.ComputeKey(t.Context(), seed, leaves)
		require.NoError(t, err)
		require.Equal(t, cpu, key)
	})

	t.Run("buffer reuse", func(t *testing.T) {
		requireNodes(t, worker, otherSeed, conformanceSubtreeHeight+1, 7, 3)
	})

	t.Run("cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		start := time.Now()
		result, err := worker.HashTree(ctx, gpu.TreeJob{
			Prefix: vrf.KernelPrefix(seed),
			Height: conformanceSubtreeHeight + 4,
			Count:  4,
		})

		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, result)
		require.Less(t, time.Since(start), conformanceCancelTimeout)

		requireNodes(t, worker, otherSeed, conformanceSubtreeHeight+2, 9, 2)

		tree, err := xmss.NewTree(seed, pq.FullRange)
		require.NoError(t, err)

		xmssResult, err := worker.HashXMSS(ctx, gpu.XMSSJob{Key: tree.KernelKey(), Count: 2})
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, xmssResult)

		requireXMSSNodes(t, worker, otherSeed, pq.FullRange, 9, 2)
	})

	closed = true

	require.NoError(t, worker.Close())
}

// requireNodes hashes one job on worker and compares its nodes with the reference
// worker's.
func requireNodes(
	t *testing.T, worker gpu.Worker, seed [32]byte, height int, first uint64, count int,
) {
	t.Helper()

	ctx := t.Context()
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Height: height, First: first, Count: count}

	want, err := NewReferenceWorker(worker.Info(), worker.SubtreeHeight()).HashTree(ctx, job)
	require.NoError(t, err)

	got, err := worker.HashTree(ctx, job)
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Len(t, got.Nodes, count)

	for i := range want.Nodes {
		require.Equal(t, hex.EncodeToString(want.Nodes[i][:]),
			hex.EncodeToString(got.Nodes[i][:]), "node %d", first+uint64(i))
	}
}

// requireXMSSNodes hashes one leanXMSS job for the key of seed over leaves on worker and
// compares its nodes with the reference worker's.
func requireXMSSNodes(
	t *testing.T, worker gpu.Worker, seed [32]byte, leaves pq.Range, first uint32, count int,
) {
	t.Helper()

	ctx := t.Context()

	tree, err := xmss.NewTree(seed, leaves)
	require.NoError(t, err)

	job := gpu.XMSSJob{Key: tree.KernelKey(), First: first, Count: count}

	want, err := NewReferenceWorker(worker.Info(), worker.SubtreeHeight()).HashXMSS(ctx, job)
	require.NoError(t, err)

	got, err := worker.HashXMSS(ctx, job)
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Len(t, got.Nodes, count)

	for i := range want.Nodes {
		require.Equal(t, hex.EncodeToString(want.Nodes[i][:]),
			hex.EncodeToString(got.Nodes[i][:]), "node %d", first+uint32(i))
	}
}

// requireKey hashes the key of seed over slots with a device hasher on worker and
// compares it with the CPU's.
func requireKey(t *testing.T, worker gpu.Worker, seed [32]byte, slots pq.Range) {
	t.Helper()

	ctx := t.Context()

	// The hasher is not closed: that would close the worker under test.
	key, err := vrf.NewDeviceHasher(worker).Key(ctx, seed, slots)
	require.NoError(t, err)

	cpu, err := vrf.ComputeKey(ctx, seed, slots)
	require.NoError(t, err)
	require.Equal(t, hex.EncodeToString(cpu.Root[:]), hex.EncodeToString(key.Root[:]))
	require.Equal(t, cpu.Cache, key.Cache)
}

func conformanceBytes32(t *testing.T, s string) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return [32]byte(raw)
}
