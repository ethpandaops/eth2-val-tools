package vrf

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

type deviceHasher struct {
	worker gpu.Worker
}

var _ Hasher = (*deviceHasher)(nil)

// NewDeviceHasher returns the hasher that hashes keys on a GPU worker. The worker
// hashes the nodes of the cached layer that are whole subtrees of slots of the range;
// the CPU hashes the nodes at the ends of the range that are not, and the levels above
// the layer. Every result of the worker is verified: three of its nodes are hashed
// again on the CPU. A range whose layer is below the subtree height of the worker is
// hashed on the CPU, which takes a moment. Close closes the worker.
func NewDeviceHasher(worker gpu.Worker) Hasher {
	return &deviceHasher{worker: worker}
}

// Name implements Hasher.
func (h *deviceHasher) Name() string {
	info := h.worker.Info()

	return info.ID() + " (" + info.Name + ")"
}

// UsesCPU implements Hasher.
func (*deviceHasher) UsesCPU() bool {
	return false
}

// Key implements Hasher.
func (h *deviceHasher) Key(ctx context.Context, seed [32]byte, slots pq.Range) (Key, error) {
	if err := slots.Validate(); err != nil {
		return Key{}, err
	}

	t := newTree(seed, slots)
	height := LayerHeight(slots)

	// The nodes of the layer from first to last, of which those from whole on, count
	// of them, have no slot outside the range below them.
	first, last := t.first>>height, t.last>>height
	whole, end := first, last+1

	if t.first != first<<height {
		whole++
	}

	if t.last+1 != end<<height {
		end--
	}

	if height < h.worker.SubtreeHeight() || whole >= end {
		return ComputeKey(ctx, seed, slots)
	}

	count := end - whole

	result, err := h.worker.HashTree(ctx, gpu.TreeJob{
		Prefix: KernelPrefix(seed),
		Height: height,
		First:  whole,
		Count:  int(count),
	})
	if err != nil {
		return Key{}, err
	}

	if result == nil {
		return Key{}, errors.New("gpu returned no result")
	}

	if uint64(len(result.Nodes)) != count {
		return Key{}, fmt.Errorf("gpu returned %d nodes, want %d", len(result.Nodes), count)
	}

	// The first, the last and one node between them that the nodes themselves pick.
	pick := binary.LittleEndian.Uint64(result.Nodes[count/2][:]) % count

	for _, i := range [...]uint64{0, count - 1, pick} {
		if err := ctx.Err(); err != nil {
			return Key{}, err
		}

		if want := t.node(height, whole+i); result.Nodes[i] != want {
			return Key{}, fmt.Errorf("gpu hashed node %d at height %d to %x, cpu to %x",
				whole+i, height, result.Nodes[i], want)
		}
	}

	layer := make([]Value, last-first+1)
	copy(layer[whole-first:], result.Nodes)

	if whole != first {
		layer[0] = t.node(height, first)
	}

	if end != last+1 {
		layer[last-first] = t.node(height, last)
	}

	return t.key(layer), nil
}

// Close implements Hasher.
func (h *deviceHasher) Close() error {
	return h.worker.Close()
}
