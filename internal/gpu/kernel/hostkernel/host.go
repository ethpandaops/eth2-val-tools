//go:build cgo

// Package hostkernel runs the GPU kernel of the VRF tree on the CPU. It exists for
// tests only: it compiles the kernel source that ships to the GPUs (platform.h and vrf.h
// of the kernel package) as host C, so that the kernel logic is executed by every test
// run with cgo, on machines without a GPU too. Nothing outside _test.go files may
// import it.
package hostkernel

/*
void pqvrf_host_subtree(const unsigned long long *pre, unsigned long long *out,
                        unsigned int first, unsigned int base, unsigned int count,
                        unsigned int subh);
void pqvrf_host_reduce(const unsigned long long *in, unsigned long long *out,
                       unsigned int count);
void pqvrf_host_xmss_leaves(const unsigned long long *key, unsigned long long *out,
                            unsigned int first, unsigned int base, unsigned int count);
void pqvrf_host_xmss_reduce(const unsigned long long *key, const unsigned long long *in,
                            unsigned long long *out, unsigned int level,
                            unsigned int first, unsigned int count);
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	// host.c includes the sources of the kernel package. The import makes the Go build
	// cache see them: an edit of platform.h or vrf.h changes the kernel package, which
	// embeds them, and with it everything that imports it.
	_ "github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
)

const (
	// name is the device name of the worker.
	name = "cuda kernel on the host"
	// subtreeParts is the number of calls the subtrees of one job are split into, as
	// the CUDA backend splits its launches.
	subtreeParts = 8
	// maxSubtrees is the highest number of subtrees of a job: a CPU takes minutes for
	// more.
	maxSubtrees = 1 << 12
	// maxXMSSNodes is the highest number of nodes of a leanXMSS job: a CPU takes
	// minutes for more.
	maxXMSSNodes = 16
)

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the host kernel worker is closed")

type worker struct {
	subtreeHeight int

	mu     sync.Mutex
	closed bool
}

var _ gpu.Worker = (*worker)(nil)

// NewWorker returns a worker that hashes with the kernel code on the CPU, in the steps
// a GPU backend takes: subtree roots first, then one reduce pass per level. An invalid
// subtree height is reported by HashTree.
func NewWorker(subtreeHeight int) gpu.Worker {
	return &worker{subtreeHeight: subtreeHeight}
}

// Info implements gpu.Worker.
func (*worker) Info() gpu.Info {
	return gpu.Info{Backend: gpu.BackendCUDA, Name: name}
}

// SubtreeHeight implements gpu.Worker.
func (w *worker) SubtreeHeight() int {
	return w.subtreeHeight
}

// HashTree implements gpu.Worker.
func (w *worker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	layout, err := gpu.NewLayout(job, w.subtreeHeight)
	if err != nil {
		return nil, err
	}

	if layout.Subtrees() > maxSubtrees {
		return nil, fmt.Errorf("the host kernel hashes up to %d subtrees, the job has %d",
			maxSubtrees, layout.Subtrees())
	}

	nodes := make([]uint64, layout.Nodes()*gpu.NodeLanes)
	prefix := job.Prefix

	for _, part := range layout.Parts(subtreeParts, 1) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		C.pqvrf_host_subtree(lanePointer(prefix[:], 0), lanePointer(nodes, 0),
			C.uint(layout.FirstSubtree), C.uint(part.Base), C.uint(part.Count),
			C.uint(w.subtreeHeight))
	}

	for k := range layout.Top() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		in, _ := layout.Level(k)
		out, count := layout.Level(k + 1)

		C.pqvrf_host_reduce(lanePointer(nodes, in), lanePointer(nodes, out), C.uint(count))
	}

	offset, count := layout.Level(layout.Top())
	result := &gpu.TreeResult{Nodes: make([]gpu.Node, count)}

	for i := range result.Nodes {
		result.Nodes[i] = gpu.NodeFromLanes(nodes[(offset+uint64(i))*gpu.NodeLanes:])
	}

	return result, nil
}

// HashXMSS implements gpu.Worker.
func (w *worker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	layout, err := gpu.NewXMSSLayout(job)
	if err != nil {
		return nil, err
	}

	if job.Count > maxXMSSNodes {
		return nil, fmt.Errorf("the host kernel hashes up to %d leanXMSS nodes, the job has %d",
			maxXMSSNodes, job.Count)
	}

	nodes := make([]uint64, layout.Nodes()*gpu.XMSSNodeLanes)
	key := job.Key

	for _, part := range layout.Parts(subtreeParts, 1) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		C.pqvrf_host_xmss_leaves((*C.ulonglong)(unsafe.Pointer(&key[0])), xmssPointer(nodes, 0),
			C.uint(layout.FirstSubtree), C.uint(part.Base), C.uint(part.Count))
	}

	for k := range layout.Top() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		in, _ := layout.Level(k)
		out, count := layout.Level(k + 1)

		C.pqvrf_host_xmss_reduce((*C.ulonglong)(unsafe.Pointer(&key[0])),
			xmssPointer(nodes, in), xmssPointer(nodes, out),
			C.uint(k+1), C.uint(layout.FirstSubtree>>(k+1)), C.uint(count))
	}

	offset, count := layout.Level(layout.Top())
	result := &gpu.XMSSResult{Nodes: make([]gpu.XMSSNode, count)}

	for i := range result.Nodes {
		result.Nodes[i] = gpu.XMSSNodeFromLanes(nodes[(offset+uint64(i))*gpu.XMSSNodeLanes:])
	}

	return result, nil
}

// Close implements gpu.Worker.
func (w *worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.closed = true

	return nil
}

// lanePointer returns the C pointer to the node at index of a lane buffer.
func lanePointer(lanes []uint64, index uint64) *C.ulonglong {
	return (*C.ulonglong)(unsafe.Pointer(&lanes[index*gpu.NodeLanes]))
}

// xmssPointer returns the C pointer to the leanXMSS node at index of a lane buffer.
func xmssPointer(lanes []uint64, index uint64) *C.ulonglong {
	return (*C.ulonglong)(unsafe.Pointer(&lanes[index*gpu.XMSSNodeLanes]))
}
