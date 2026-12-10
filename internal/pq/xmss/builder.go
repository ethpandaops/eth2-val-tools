package xmss

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"

	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

const (
	// cpuChunkNodes is the number of nodes the CPU builder hashes between two calls of
	// emit: 2^18 leaves, seconds on all cores.
	cpuChunkNodes = 1 << 8
	// deviceJobNodes is the number of nodes of one job of the device builder.
	deviceJobNodes = gpu.MaxXMSSNodes
	// verifyingJobs is the number of jobs whose nodes the CPU checks at a time, while
	// the device hashes the next ones.
	verifyingJobs = 2
)

// Builder hashes the nodes of the cache of leanXMSS keys. A builder is safe for use by
// several goroutines.
type Builder interface {
	// Name says where the keys are hashed, for log lines.
	Name() string
	// Nodes hashes count nodes of CacheLevel of the tree from the node with the index
	// first on, all of which are nodes of the cache of the key. It hands them to emit
	// in runs, each with the index of its first node. The runs do not overlap, cover
	// all nodes and come in any order, one at a time. A run that was handed over is
	// right, also when Nodes returns an error after it: what emit stores can be kept.
	Nodes(ctx context.Context, t *Tree, first uint32, count int, emit func(first uint32, nodes []Node) error) error
}

// BuildKey hashes the key of seed over leaves on a builder.
func BuildKey(ctx context.Context, builder Builder, seed [32]byte, leaves pq.Range) (Key, error) {
	t, err := NewTree(seed, leaves)
	if err != nil {
		return Key{}, err
	}

	first, count := t.CacheNodes()
	nodes := make([]Node, count)

	err = builder.Nodes(ctx, t, first, count, func(at uint32, run []Node) error {
		copy(nodes[at-first:], run)

		return nil
	})
	if err != nil {
		return Key{}, err
	}

	return t.Key(nodes)
}

// checkNodes rejects nodes that are not nodes of the cache of the key of t.
func checkNodes(t *Tree, first uint32, count int) error {
	cacheFirst, cacheCount := t.CacheNodes()

	if count < 1 || first < cacheFirst || uint64(first)+uint64(count) > uint64(cacheFirst)+uint64(cacheCount) {
		return fmt.Errorf("no %d nodes from node %d on in the cache of a key over the leaves %s",
			count, first, t.leaves)
	}

	return nil
}

type cpuBuilder struct{}

var _ Builder = (*cpuBuilder)(nil)

// NewCPUBuilder returns the builder that hashes on all CPU cores, without leanVM.
func NewCPUBuilder() Builder {
	return &cpuBuilder{}
}

// Name implements Builder.
func (*cpuBuilder) Name() string {
	return "cpu"
}

// Nodes implements Builder.
func (*cpuBuilder) Nodes(
	ctx context.Context, t *Tree, first uint32, count int, emit func(first uint32, nodes []Node) error,
) error {
	if err := checkNodes(t, first, count); err != nil {
		return err
	}

	for done := 0; done < count; done += cpuChunkNodes {
		nodes := make([]Node, min(cpuChunkNodes, count-done))
		at := first + uint32(done)

		if err := hashNodes(ctx, t, at, nodes); err != nil {
			return err
		}

		if err := emit(at, nodes); err != nil {
			return err
		}
	}

	return nil
}

type deviceBuilder struct {
	worker gpu.Worker
	// jobNodes is the highest number of nodes of one job.
	jobNodes int
}

var _ Builder = (*deviceBuilder)(nil)

// NewDeviceBuilder returns the builder that hashes on a GPU worker. The worker hashes
// the nodes whose leaves are all leaves of the key, in jobs of up to 4096 nodes; the
// CPU hashes the nodes at the ends of the range that are cut by it. Every job of the
// worker is verified before its nodes are handed over: three of them are hashed again
// on the CPU, while the worker hashes the next job. The builder does not close the
// worker.
func NewDeviceBuilder(worker gpu.Worker) Builder {
	return &deviceBuilder{worker: worker, jobNodes: deviceJobNodes}
}

// Name implements Builder.
func (b *deviceBuilder) Name() string {
	info := b.worker.Info()

	return info.ID() + " (" + info.Name + ")"
}

// Nodes implements Builder.
func (b *deviceBuilder) Nodes(
	ctx context.Context, t *Tree, first uint32, count int, emit func(first uint32, nodes []Node) error,
) error {
	if err := checkNodes(t, first, count); err != nil {
		return err
	}

	var mu sync.Mutex

	handOver := func(at uint32, nodes []Node) error {
		mu.Lock()
		defer mu.Unlock()

		return emit(at, nodes)
	}

	wholeFirst, wholeCount := t.WholeNodes()
	wholeEnd := uint64(wholeFirst) + uint64(wholeCount)
	end := uint64(first) + uint64(count)
	key := t.KernelKey()

	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(verifyingJobs)

	var jobErr error

	for at := uint64(first); at < end && jobErr == nil; {
		if jobErr = gctx.Err(); jobErr != nil {
			break
		}

		if at < uint64(wholeFirst) || at >= wholeEnd {
			// A node the range cuts: some of the leaves below it are surrogates.
			jobErr = handOver(uint32(at), []Node{t.node(CacheLevel, uint32(at))})
			at++

			continue
		}

		job := gpu.XMSSJob{
			Key:   key,
			First: uint32(at),
			Count: int(min(min(end, wholeEnd)-at, uint64(b.jobNodes))),
		}

		var nodes []Node

		if nodes, jobErr = b.hash(gctx, job); jobErr != nil {
			break
		}

		g.Go(func() error {
			if err := verifyNodes(gctx, t, job.First, nodes); err != nil {
				return err
			}

			return handOver(job.First, nodes)
		})

		at += uint64(job.Count)
	}

	// A job that was stopped because the nodes of another are wrong did not fail: the
	// wrong nodes are the error.
	if err := g.Wait(); err != nil {
		return err
	}

	return jobErr
}

// hash runs one job on the worker.
func (b *deviceBuilder) hash(ctx context.Context, job gpu.XMSSJob) ([]Node, error) {
	result, err := b.worker.HashXMSS(ctx, job)
	if err != nil {
		return nil, err
	}

	if result == nil {
		return nil, errors.New("gpu returned no result")
	}

	if len(result.Nodes) != job.Count {
		return nil, fmt.Errorf("gpu returned %d nodes, want %d", len(result.Nodes), job.Count)
	}

	return result.Nodes, nil
}

// verifyNodes hashes the first node, the last node and one node between them, which the
// nodes themselves pick, again on the CPU, each on its own goroutine.
func verifyNodes(ctx context.Context, t *Tree, first uint32, nodes []Node) error {
	count := uint64(len(nodes))
	picked := []uint64{0, count - 1, binary.LittleEndian.Uint64(nodes[count/2][:]) % count}

	g, gctx := errgroup.WithContext(ctx)

	for n, i := range picked {
		// The same node is not hashed twice.
		if (n > 0 && i == picked[0]) || (n > 1 && i == picked[1]) {
			continue
		}

		g.Go(func() error {
			if err := gctx.Err(); err != nil {
				return err
			}

			index := first + uint32(i)

			if want := t.node(CacheLevel, index); nodes[i] != want {
				return fmt.Errorf("gpu hashed node %d of level %d to %x, cpu to %x",
					index, CacheLevel, nodes[i], want)
			}

			return nil
		})
	}

	return g.Wait()
}
