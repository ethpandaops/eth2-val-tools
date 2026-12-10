package xmss

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// fakeWorker is a GPU worker that hashes leanXMSS jobs with the tree of this package,
// records them and, with corrupt, changes their results the way a broken kernel or a
// bit flip in GPU memory would.
type fakeWorker struct {
	gpu.Worker // no other method is called

	mu      sync.Mutex
	jobs    []gpu.XMSSJob
	corrupt func(job gpu.XMSSJob, result *gpu.XMSSResult) (*gpu.XMSSResult, error)
}

func (w *fakeWorker) Info() gpu.Info {
	return gpu.Info{Backend: gpu.BackendCUDA, Index: 1, Name: "Test GPU"}
}

func (w *fakeWorker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w.mu.Lock()
	w.jobs = append(w.jobs, job)
	w.mu.Unlock()

	tree := TreeFromKernelKey(job.Key)
	result := &gpu.XMSSResult{Nodes: make([]gpu.XMSSNode, job.Count)}

	if err := hashNodes(ctx, tree, job.First, result.Nodes); err != nil {
		return nil, err
	}

	if w.corrupt != nil {
		return w.corrupt(job, result)
	}

	return result, nil
}

// run is one run of nodes a builder handed over.
type run struct {
	first uint32
	count int
}

// buildWith hashes the key of the vector seed over leaves with a device builder on
// worker, with jobs of at most jobNodes nodes, and returns the key and the runs.
func buildWith(t *testing.T, worker gpu.Worker, leaves pq.Range, jobNodes int) (Key, []run, error) {
	t.Helper()

	tree := vectorTree(t, leaves)
	builder := &deviceBuilder{worker: worker, jobNodes: jobNodes}

	first, count := tree.CacheNodes()
	nodes := make([]Node, count)
	seen := make([]bool, count)

	var runs []run

	err := builder.Nodes(t.Context(), tree, first, count, func(at uint32, got []Node) error {
		runs = append(runs, run{first: at, count: len(got)})

		for i := range got {
			require.False(t, seen[int(at-first)+i], "node %d was handed over twice", at+uint32(i))
			seen[int(at-first)+i] = true
		}

		copy(nodes[at-first:], got)

		return nil
	})
	if err != nil {
		return Key{}, runs, err
	}

	for i, ok := range seen {
		require.True(t, ok, "node %d was not handed over", first+uint32(i))
	}

	key, err := tree.Key(nodes)
	require.NoError(t, err)

	return key, runs, nil
}

func TestDeviceBuilder(t *testing.T) {
	tests := []struct {
		name     string
		leaves   pq.Range
		jobNodes int
		// The jobs the worker gets, as first node and count.
		jobs []run
	}{
		{"whole nodes in one job", pq.Range{First: 0, Last: 4095}, 16, []run{{0, 4}}},
		{"whole nodes in jobs of two", pq.Range{First: 1024, Last: 6143}, 2, []run{{1, 2}, {3, 2}, {5, 1}}},
		{"the first node is cut", pq.Range{First: 1, Last: 3071}, 16, []run{{1, 2}}},
		{"the last node is cut", pq.Range{First: 2048, Last: 4100}, 16, []run{{2, 2}}},
		{"both ends are cut", pq.Range{First: 100, Last: 5000}, 2, []run{{1, 2}, {3, 1}}},
		{"no whole node", pq.Range{First: 100, Last: 1500}, 16, nil},
		{"a few leaves", pq.Range{First: 0, Last: 15}, 16, nil},
		{"the end of the tree", pq.Range{First: 1<<32 - 2048, Last: 1<<32 - 1}, 16, []run{{1<<22 - 2, 2}}},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			worker := &fakeWorker{}

			key, runs, err := buildWith(t, worker, test.leaves, test.jobNodes)
			require.NoError(t, err)

			want, err := ComputeKey(t.Context(), vectorTree(t, test.leaves).seed, test.leaves)
			require.NoError(t, err)
			assert.Equal(t, want, key)

			jobs := make([]run, 0, len(worker.jobs))
			for _, job := range worker.jobs {
				assert.Equal(t, vectorTree(t, test.leaves).KernelKey(), job.Key)

				jobs = append(jobs, run{first: job.First, count: job.Count})
			}

			assert.Equal(t, test.jobs, append([]run(nil), jobs...))

			// A run per job, and one per node the range cuts.
			_, cacheCount := CacheNodes(test.leaves)
			_, wholeCount := WholeNodes(test.leaves)
			assert.Len(t, runs, len(test.jobs)+cacheCount-wholeCount)
		})
	}
}

func TestDeviceBuilderProperties(t *testing.T) {
	builder := NewDeviceBuilder(&fakeWorker{})

	assert.Equal(t, "cuda:1 (Test GPU)", builder.Name())
	assert.Equal(t, "cpu", NewCPUBuilder().Name())

	tree := vectorTree(t, pq.Range{First: 2048, Last: 4095})
	emit := func(uint32, []Node) error { return nil }

	for _, b := range []Builder{builder, NewCPUBuilder()} {
		for _, nodes := range []run{{2, 0}, {1, 1}, {2, 3}, {4, 1}, {2, -1}} {
			err := b.Nodes(t.Context(), tree, nodes.first, nodes.count, emit)
			require.ErrorContains(t, err, "in the cache of a key over the leaves 2048:4095",
				"%s: %d nodes from %d", b.Name(), nodes.count, nodes.first)
		}
	}
}

func TestDeviceBuilderRejects(t *testing.T) {
	// 8 whole nodes in jobs of 4.
	leaves := pq.Range{First: 0, Last: 8191}

	errDevice := errors.New("the gpu fell off the bus")

	flip := func(first uint32, node int) func(gpu.XMSSJob, *gpu.XMSSResult) (*gpu.XMSSResult, error) {
		return func(job gpu.XMSSJob, result *gpu.XMSSResult) (*gpu.XMSSResult, error) {
			if job.First == first {
				result.Nodes[node][17] ^= 0x80
			}

			return result, nil
		}
	}

	tests := []struct {
		name    string
		corrupt func(gpu.XMSSJob, *gpu.XMSSResult) (*gpu.XMSSResult, error)
		wantErr string
		wantIs  error
	}{
		{name: "device error",
			corrupt: func(gpu.XMSSJob, *gpu.XMSSResult) (*gpu.XMSSResult, error) { return nil, errDevice },
			wantIs:  errDevice},
		{name: "no result",
			corrupt: func(gpu.XMSSJob, *gpu.XMSSResult) (*gpu.XMSSResult, error) { return nil, nil },
			wantErr: "gpu returned no result"},
		{name: "a node is missing",
			corrupt: func(_ gpu.XMSSJob, result *gpu.XMSSResult) (*gpu.XMSSResult, error) {
				result.Nodes = result.Nodes[:3]

				return result, nil
			},
			wantErr: "gpu returned 3 nodes, want 4"},
		{name: "the first node of the first job is wrong", corrupt: flip(0, 0),
			wantErr: "gpu hashed node 0 of level 10 to"},
		{name: "the last node of the first job is wrong", corrupt: flip(0, 3),
			wantErr: "gpu hashed node 3 of level 10 to"},
		{name: "the first node of the second job is wrong", corrupt: flip(4, 0),
			wantErr: "gpu hashed node 4 of level 10 to"},
		{name: "the last node of the second job is wrong", corrupt: flip(4, 3),
			wantErr: "gpu hashed node 7 of level 10 to"},
		{name: "all nodes are wrong",
			corrupt: func(_ gpu.XMSSJob, result *gpu.XMSSResult) (*gpu.XMSSResult, error) {
				for i := range result.Nodes {
					result.Nodes[i][0] ^= 1
				}

				return result, nil
			},
			wantErr: "of level 10 to"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			_, _, err := buildWith(t, &fakeWorker{corrupt: test.corrupt}, leaves, 4)
			if test.wantIs != nil {
				require.ErrorIs(t, err, test.wantIs)
			} else {
				require.ErrorContains(t, err, test.wantErr)
			}
		})
	}

	t.Run("the run of a job is not handed over when its nodes are wrong", func(t *testing.T) {
		_, runs, err := buildWith(t, &fakeWorker{corrupt: flip(4, 3)}, leaves, 4)
		require.Error(t, err)

		for _, r := range runs {
			assert.NotEqual(t, uint32(4), r.first)
		}
	})

	t.Run("an error of emit stops the builder", func(t *testing.T) {
		errStore := errors.New("the disk is full")
		tree := vectorTree(t, leaves)

		err := NewDeviceBuilder(&fakeWorker{}).Nodes(t.Context(), tree, 0, 8,
			func(uint32, []Node) error { return errStore })
		require.ErrorIs(t, err, errStore)

		err = NewCPUBuilder().Nodes(t.Context(), tree, 0, 8,
			func(uint32, []Node) error { return errStore })
		require.ErrorIs(t, err, errStore)
	})

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		tree := vectorTree(t, leaves)
		emit := func(uint32, []Node) error { return nil }

		for _, b := range []Builder{NewDeviceBuilder(&fakeWorker{}), NewCPUBuilder()} {
			require.ErrorIs(t, b.Nodes(ctx, tree, 0, 8, emit), context.Canceled, b.Name())
		}

		_, err := BuildKey(ctx, NewCPUBuilder(), tree.seed, leaves)
		require.ErrorIs(t, err, context.Canceled)
	})
}

func TestCPUBuilder(t *testing.T) {
	leaves := pq.Range{First: 5, Last: 15}
	tree := vectorTree(t, leaves)

	key, err := BuildKey(t.Context(), NewCPUBuilder(), tree.seed, leaves)
	require.NoError(t, err)

	want, err := ComputeKey(t.Context(), tree.seed, leaves)
	require.NoError(t, err)
	assert.Equal(t, want, key)

	_, err = BuildKey(t.Context(), NewCPUBuilder(), tree.seed, pq.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")
}
