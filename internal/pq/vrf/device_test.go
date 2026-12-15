package vrf_test

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

var testInfo = gpu.Info{Backend: gpu.BackendCUDA, Index: 1, Name: "Test GPU", Vendor: "NVIDIA"}

// recordingWorker records the jobs of the worker it wraps and, with corrupt, changes
// their results the way a broken kernel or a bit flip in GPU memory would.
type recordingWorker struct {
	gpu.Worker
	jobs    []gpu.TreeJob
	corrupt func(result *gpu.TreeResult) (*gpu.TreeResult, error)
}

func (w *recordingWorker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	w.jobs = append(w.jobs, job)

	result, err := w.Worker.HashTree(ctx, job)
	if err != nil || w.corrupt == nil {
		return result, err
	}

	return w.corrupt(result)
}

func TestDeviceHasher(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedB)

	tests := []struct {
		name          string
		subtreeHeight int
		slots         pq.Range
		// The job the worker gets; a Count of 0 means that the CPU hashes the key.
		want gpu.TreeJob
	}{
		{"whole nodes of the layer", 10, pq.Range{Last: 1<<20 - 1},
			gpu.TreeJob{Height: 10, First: 0, Count: 1024}},
		{"whole nodes in the middle of the tree", 10, pq.Range{First: 1 << 30, Last: 1<<30 + 1<<19 - 1},
			gpu.TreeJob{Height: 10, First: 1 << 20, Count: 512}},
		{"the first node is cut", 10, pq.Range{First: 1, Last: 1<<19 - 1},
			gpu.TreeJob{Height: 10, First: 1, Count: 511}},
		{"the last node is cut", 10, pq.Range{First: 1 << 20, Last: 1<<20 + 1<<19 - 2},
			gpu.TreeJob{Height: 10, First: 1024, Count: 511}},
		{"both ends are cut", 10, pq.Range{First: 3000, Last: 3000 + 1<<19},
			gpu.TreeJob{Height: 10, First: 3, Count: 511}},
		{"a layer above the subtrees", 10, pq.Range{First: 1 << 22, Last: 1<<22 + 1<<21 - 1},
			gpu.TreeJob{Height: 11, First: 1 << 11, Count: 1024}},
		{"the layer is below the subtrees", 11, pq.Range{Last: 1<<20 - 1}, gpu.TreeJob{}},
		{"a small range", 10, pq.Range{First: 5, Last: 5000}, gpu.TreeJob{}},
		{"one slot", 10, pq.Range{First: 77, Last: 77}, gpu.TreeJob{}},
		{"the first and the last node are cut", 10, pq.Range{First: 1, Last: 1<<19 - 2}, gpu.TreeJob{Height: 10, First: 1, Count: 510}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			worker := &recordingWorker{Worker: gputest.NewReferenceWorker(testInfo, tt.subtreeHeight)}
			hasher := vrf.NewDeviceHasher(worker)

			key, err := hasher.Key(ctx, seed, tt.slots)
			require.NoError(t, err)

			want, err := vrf.ComputeKey(ctx, seed, tt.slots)
			require.NoError(t, err)
			assert.Equal(t, want, key)
			assert.Len(t, key.Cache, vrf.CacheSize(tt.slots))

			if tt.want.Count == 0 {
				assert.Empty(t, worker.jobs)
			} else {
				tt.want.Prefix = vrf.KernelPrefix(seed)
				assert.Equal(t, []gpu.TreeJob{tt.want}, worker.jobs)
			}

			require.NoError(t, hasher.Close())
		})
	}
}

func TestDeviceHasherProperties(t *testing.T) {
	worker := gputest.NewReferenceWorker(testInfo, 10)
	hasher := vrf.NewDeviceHasher(worker)

	assert.Equal(t, "cuda:1 (Test GPU)", hasher.Name())
	assert.False(t, hasher.UsesCPU())

	_, err := hasher.Key(t.Context(), bytes32(t, seedB), pq.Range{First: 9, Last: 8})
	require.ErrorContains(t, err, "the last index is before the first")

	// Close closes the worker.
	require.NoError(t, hasher.Close())

	_, err = worker.HashTree(t.Context(), gpu.TreeJob{
		Prefix: vrf.KernelPrefix(bytes32(t, seedB)),
		Height: 10,
		Count:  1,
	})
	require.Error(t, err)
}

func TestDeviceHasherRejects(t *testing.T) {
	// 512 nodes of height 10: the node the hasher picks for its third check is one of
	// them, the others are checked first and last.
	slots := pq.Range{Last: 1<<19 - 1}
	seed := bytes32(t, seedB)

	errDevice := errors.New("the gpu fell off the bus")

	flip := func(node int) func(*gpu.TreeResult) (*gpu.TreeResult, error) {
		return func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
			result.Nodes[node][35] ^= 0x80

			return result, nil
		}
	}

	tests := []struct {
		name    string
		corrupt func(result *gpu.TreeResult) (*gpu.TreeResult, error)
		wantErr string
		wantIs  error
	}{
		{name: "device error",
			corrupt: func(*gpu.TreeResult) (*gpu.TreeResult, error) { return nil, errDevice },
			wantIs:  errDevice},
		{name: "no result",
			corrupt: func(*gpu.TreeResult) (*gpu.TreeResult, error) { return nil, nil },
			wantErr: "gpu returned no result"},
		{name: "a node is missing",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Nodes = result.Nodes[:len(result.Nodes)-1]

				return result, nil
			},
			wantErr: "gpu returned 511 nodes, want 512"},
		{name: "a node too many",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Nodes = append(result.Nodes, gpu.Node{})

				return result, nil
			},
			wantErr: "gpu returned 513 nodes, want 512"},
		{name: "the first node is wrong", corrupt: flip(0),
			wantErr: "gpu hashed node 0 at height 10 to"},
		{name: "the last node is wrong", corrupt: flip(511),
			wantErr: "gpu hashed node 511 at height 10 to"},
		{name: "all nodes are wrong",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				for i := range result.Nodes {
					result.Nodes[i][0] ^= 1
				}

				return result, nil
			},
			wantErr: "gpu hashed node 0 at height 10 to"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hasher := vrf.NewDeviceHasher(&recordingWorker{
				Worker:  gputest.NewReferenceWorker(testInfo, 10),
				corrupt: tt.corrupt,
			})

			key, err := hasher.Key(t.Context(), seed, slots)
			if tt.wantIs != nil {
				require.ErrorIs(t, err, tt.wantIs)
			} else {
				require.ErrorContains(t, err, tt.wantErr)
			}

			assert.Equal(t, vrf.Key{}, key)
		})
	}

	// The node between the first and the last that the hasher checks is picked by the
	// nodes: one of the wrong nodes is found, whichever is picked.
	t.Run("the nodes between the first and the last are wrong", func(t *testing.T) {
		hasher := vrf.NewDeviceHasher(&recordingWorker{
			Worker: gputest.NewReferenceWorker(testInfo, 10),
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				for i := 1; i < len(result.Nodes)-1; i++ {
					result.Nodes[i][7] ^= 0x10
				}

				return result, nil
			},
		})

		_, err := hasher.Key(t.Context(), seed, slots)
		require.ErrorContains(t, err, "at height 10 to")
	})
}

func TestDeviceHasherCancelled(t *testing.T) {
	seed := bytes32(t, seedB)
	hasher := vrf.NewDeviceHasher(gputest.NewReferenceWorker(testInfo, 10))

	cancelled, cancel := context.WithCancel(t.Context())
	cancel()

	for _, slots := range []pq.Range{{Last: 1<<19 - 1}, {Last: 100}} {
		_, err := hasher.Key(cancelled, seed, slots)
		require.ErrorIs(t, err, context.Canceled, "slots %s", slots)
	}

	// The hasher works after a cancelled key.
	key, err := hasher.Key(t.Context(), seed, pq.Range{Last: 1<<19 - 1})
	require.NoError(t, err)

	want, err := vrf.ComputeKey(t.Context(), seed, pq.Range{Last: 1<<19 - 1})
	require.NoError(t, err)
	assert.Equal(t, want, key)
}
