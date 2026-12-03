//go:build cgo

// Package hostkernel runs the GPU kernel of the VRF tree on the CPU. It exists for
// tests only: it compiles the kernel source that ships to the GPUs (platform.h and vrf.h
// of the kernel package) as host C, so that the kernel logic is executed by every test
// run with cgo, on machines without a GPU too. Nothing outside _test.go files may
// import it.
package hostkernel

/*
void pqvrf_host_subtree(const unsigned long long *pre, unsigned long long *out,
                        unsigned int base, unsigned int count, unsigned int subh);
void pqvrf_host_reduce(const unsigned long long *in, unsigned long long *out,
                       unsigned int count);
*/
import "C"

import (
	"context"
	"encoding/binary"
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
	// subtreeParts is the number of calls the subtrees of one tree are split into, as
	// the CUDA backend splits its launches.
	subtreeParts = 8
	// nodeLanes is the number of 64-bit lanes of a tree node.
	nodeLanes = 4
	// maxTop is the highest number of levels above the subtrees. A CPU takes minutes
	// for more, and the node buffer of 2^maxTop subtrees is 128 MiB of host memory.
	maxTop = 20
)

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the host kernel worker is closed")

type worker struct {
	subtreeHeight int

	mu     sync.Mutex
	closed bool
}

var _ gpu.Worker = (*worker)(nil)

// NewWorker returns a worker that hashes trees with the kernel code on the CPU, in the
// steps a GPU backend takes: subtree roots first, then one reduce pass per level. An
// invalid subtree height is reported by HashTree.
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

	if err := gpu.ValidateSubtreeHeight(w.subtreeHeight, job.Depth); err != nil {
		return nil, err
	}

	top := job.Depth - w.subtreeHeight
	if top > maxTop {
		return nil, fmt.Errorf("invalid tree depth %d: the host kernel hashes up to %d "+
			"levels above a subtree height of %d", job.Depth, maxTop, w.subtreeHeight)
	}

	// Level k has subtrees >> k nodes and starts at node offsets[k] of the buffer.
	subtrees := 1 << top
	offsets := make([]int, top+1)

	for k := 1; k <= top; k++ {
		offsets[k] = offsets[k-1] + subtrees>>(k-1)
	}

	nodes := make([]uint64, 2*subtrees*nodeLanes)
	prefix := job.Prefix

	parts := subtreeParts
	if subtrees < subtreeParts {
		parts = 1
	}

	count := subtrees / parts

	for part := range parts {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		C.pqvrf_host_subtree(lanePointer(prefix[:], 0), lanePointer(nodes, 0),
			C.uint(part*count), C.uint(count), C.uint(w.subtreeHeight))
	}

	for k := range top {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		C.pqvrf_host_reduce(lanePointer(nodes, offsets[k]), lanePointer(nodes, offsets[k+1]),
			C.uint(subtrees>>(k+1)))
	}

	result := &gpu.TreeResult{
		FirstSubtree: node(nodes, 0),
		Siblings:     make([][32]byte, top),
		Root:         node(nodes, offsets[top]),
	}

	for k := range top {
		result.Siblings[k] = node(nodes, offsets[k]+1)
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
func lanePointer(lanes []uint64, index int) *C.ulonglong {
	return (*C.ulonglong)(unsafe.Pointer(&lanes[index*nodeLanes]))
}

// node returns the node at index of a lane buffer: its lanes in little-endian order.
func node(lanes []uint64, index int) [32]byte {
	var out [32]byte

	for i, lane := range lanes[index*nodeLanes : (index+1)*nodeLanes] {
		binary.LittleEndian.PutUint64(out[8*i:], lane)
	}

	return out
}
