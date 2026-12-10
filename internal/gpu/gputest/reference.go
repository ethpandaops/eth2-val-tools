// Package gputest holds what the tests of the GPU layer share: a pure-Go reference
// implementation of the kernel contract, and the conformance suite every backend runs.
//
// The reference worker, device and provider are real implementations of the gpu
// contract that hash on the CPU, so the registry, the key generator and the CLI can be
// tested without cgo or hardware.
package gputest

import (
	"context"
	"encoding/binary"
	"errors"
	"sync"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// DefaultSubtreeHeight is the subtree height of a reference device opened without one.
const DefaultSubtreeHeight = gpu.MinSubtreeHeight

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the reference worker is closed")

type referenceWorker struct {
	info          gpu.Info
	subtreeHeight int

	mu     sync.Mutex
	closed bool
}

var _ gpu.Worker = (*referenceWorker)(nil)

// NewReferenceWorker returns a worker that computes what the kernels compute, in Go
// on the CPU: the root of every subtree of the given height, then the levels above
// them one by one.
func NewReferenceWorker(info gpu.Info, subtreeHeight int) gpu.Worker {
	return &referenceWorker{info: info, subtreeHeight: subtreeHeight}
}

// Info implements gpu.Worker.
func (w *referenceWorker) Info() gpu.Info {
	return w.info
}

// SubtreeHeight implements gpu.Worker.
func (w *referenceWorker) SubtreeHeight() int {
	return w.subtreeHeight
}

// HashTree implements gpu.Worker.
func (w *referenceWorker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	layout, err := gpu.NewLayout(job, w.subtreeHeight)
	if err != nil {
		return nil, err
	}

	seed, err := prefixSeed(job.Prefix)
	if err != nil {
		return nil, err
	}

	// The subtree kernel: one root per subtree.
	level := make([]gpu.Node, layout.Subtrees())

	for i := range level {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		level[i], err = vrf.Subtree(seed, w.subtreeHeight, uint64(layout.FirstSubtree)+uint64(i))
		if err != nil {
			return nil, err
		}
	}

	// The reduce kernel: one launch per level, pairs in, parents out.
	for range layout.Top() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		for i := range len(level) / 2 {
			level[i] = vrf.HashPair(level[2*i], level[2*i+1])
		}

		level = level[:len(level)/2]
	}

	return &gpu.TreeResult{Nodes: level}, nil
}

// HashXMSS implements gpu.Worker.
func (w *referenceWorker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	if _, err := gpu.NewXMSSLayout(job); err != nil {
		return nil, err
	}

	// The kernels work on the public parameter and the seed as they are.
	tree := xmss.TreeFromKernelKey(job.Key)
	nodes := make([]gpu.XMSSNode, job.Count)

	for i := range nodes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		node, err := tree.Node(xmss.CacheLevel, job.First+uint32(i))
		if err != nil {
			return nil, err
		}

		nodes[i] = node
	}

	return &gpu.XMSSResult{Nodes: nodes}, nil
}

// Close implements gpu.Worker.
func (w *referenceWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	w.closed = true

	return nil
}

// prefixSeed recovers the VRF seed from the absorbed block of secret batch 0. The kernels
// work on the lanes as they are; the reference hashes with vrf, which starts from the
// seed, and therefore accepts nothing but a block as vrf.KernelPrefix builds it.
func prefixSeed(prefix [7]uint64) ([32]byte, error) {
	var block [56]byte
	for i, lane := range prefix {
		binary.LittleEndian.PutUint64(block[8*i:], lane)
	}

	var seed [32]byte

	copy(seed[:], block[10:42])

	if prefix != vrf.KernelPrefix(seed) {
		return seed, errors.New("the job prefix is not the VRF_SECRET block of secret batch 0")
	}

	return seed, nil
}

type referenceDevice struct {
	info gpu.Info
}

var _ gpu.Device = (*referenceDevice)(nil)

// NewReferenceDevice returns a device that opens reference workers.
func NewReferenceDevice(info gpu.Info) gpu.Device {
	return &referenceDevice{info: info}
}

// Info implements gpu.Device.
func (d *referenceDevice) Info() gpu.Info {
	return d.info
}

// Open implements gpu.Device.
func (d *referenceDevice) Open(
	ctx context.Context, _ logrus.FieldLogger, opts gpu.Options,
) (gpu.Worker, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	subtreeHeight := opts.SubtreeHeight
	if subtreeHeight == 0 {
		subtreeHeight = DefaultSubtreeHeight
	}

	if err := gpu.ValidateSubtreeHeight(subtreeHeight); err != nil {
		return nil, err
	}

	return NewReferenceWorker(d.info, subtreeHeight), nil
}

type referenceProvider struct {
	backend   gpu.Backend
	available error
	devices   []gpu.Device
}

var _ gpu.Provider = (*referenceProvider)(nil)

// NewReferenceProvider returns a provider of the given backend that lists devices.
// A non-nil available makes it an unavailable backend with that reason.
func NewReferenceProvider(
	backend gpu.Backend, available error, devices ...gpu.Device,
) gpu.Provider {
	return &referenceProvider{backend: backend, available: available, devices: devices}
}

// Backend implements gpu.Provider.
func (p *referenceProvider) Backend() gpu.Backend {
	return p.backend
}

// Available implements gpu.Provider.
func (p *referenceProvider) Available() error {
	return p.available
}

// Devices implements gpu.Provider.
func (p *referenceProvider) Devices(ctx context.Context) ([]gpu.Device, error) {
	if p.available != nil {
		return nil, p.available
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	devices := make([]gpu.Device, len(p.devices))
	copy(devices, p.devices)

	return devices, nil
}
