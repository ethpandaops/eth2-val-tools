package gputest

import (
	"context"
	"encoding/hex"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

const (
	// conformanceSubtreeHeight is the subtree height the suite opens workers with.
	conformanceSubtreeHeight = 4
	// conformanceCancelTimeout bounds a HashTree call with a cancelled context.
	conformanceCancelTimeout = 10 * time.Second

	conformanceSeed      = "daf88216f203768b2b7f5ad1f660622ceed2a74e2d39c80adba2319fb494b341"
	conformanceOtherSeed = "543fc5a4d86e79a434e9741770f7ee17c25bdc31be8d61436d7f9836538b03df"
)

// RunConformance is the test suite every backend runs against its worker. open is
// called once, with the subtree height the worker must use. The suite requires that
//
//   - the raw result of a tree equals the reference worker's, and the state the device
//     hasher derives from it equals the CPU's, for several depths on one worker;
//   - a further job with another seed and a smaller depth succeeds (buffer reuse);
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

	for _, depth := range []int{5, 9, 14} {
		t.Run(fmt.Sprintf("depth %d", depth), func(t *testing.T) {
			requireTree(t, worker, seed, depth)
		})
	}

	t.Run("buffer reuse", func(t *testing.T) {
		requireTree(t, worker, otherSeed, 7)
	})

	t.Run("cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		start := time.Now()
		result, err := worker.HashTree(ctx, gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Depth: 14})

		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, result)
		require.Less(t, time.Since(start), conformanceCancelTimeout)

		requireTree(t, worker, otherSeed, 9)
	})

	closed = true

	require.NoError(t, worker.Close())
}

// requireTree hashes one tree on worker and compares the raw result with the
// reference worker's and the verified state with the CPU's.
func requireTree(t *testing.T, worker gpu.Worker, seed [32]byte, depth int) {
	t.Helper()

	ctx := t.Context()
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Depth: depth}

	want, err := NewReferenceWorker(worker.Info(), worker.SubtreeHeight()).HashTree(ctx, job)
	require.NoError(t, err)

	got, err := worker.HashTree(ctx, job)
	require.NoError(t, err)
	require.NotNil(t, got)
	require.Len(t, got.Siblings, depth-worker.SubtreeHeight())
	require.Equal(t, hex.EncodeToString(want.FirstSubtree[:]),
		hex.EncodeToString(got.FirstSubtree[:]), "first subtree")

	for k := range want.Siblings {
		require.Equal(t, hex.EncodeToString(want.Siblings[k][:]),
			hex.EncodeToString(got.Siblings[k][:]), "sibling %d", k)
	}

	require.Equal(t, hex.EncodeToString(want.Root[:]), hex.EncodeToString(got.Root[:]), "root")

	// The hasher is not closed: that would close the worker under test.
	state, err := vrf.NewDeviceHasher(worker).TreeState(ctx, seed, depth)
	require.NoError(t, err)

	cpu, err := vrf.ComputeState(ctx, seed, depth)
	require.NoError(t, err)
	require.Equal(t, cpu, state)
}

func conformanceBytes32(t *testing.T, s string) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return [32]byte(raw)
}
