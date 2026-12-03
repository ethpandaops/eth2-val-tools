package vrf

import (
	"context"
	"errors"
	"fmt"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

type deviceHasher struct {
	worker gpu.Worker
}

var _ Hasher = (*deviceHasher)(nil)

// NewDeviceHasher returns the hasher that hashes trees on a GPU worker. Every result
// is verified: the first subtree is hashed again on the CPU, and the root must follow
// from it and the siblings the GPU returned. Close closes the worker.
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

// TreeState implements Hasher.
func (h *deviceHasher) TreeState(ctx context.Context, seed [32]byte, depth int) (State, error) {
	if err := validateDepth(depth); err != nil {
		return State{}, err
	}

	subtreeHeight := h.worker.SubtreeHeight()
	if err := gpu.ValidateSubtreeHeight(subtreeHeight, depth); err != nil {
		return State{}, err
	}

	result, err := h.worker.HashTree(ctx, gpu.TreeJob{Prefix: KernelPrefix(seed), Depth: depth})
	if err != nil {
		return State{}, err
	}

	if result == nil {
		return State{}, errors.New("gpu returned no result")
	}

	if top := depth - subtreeHeight; len(result.Siblings) != top {
		return State{}, fmt.Errorf("gpu returned %d siblings, want %d", len(result.Siblings), top)
	}

	state, err := ComputeState(ctx, seed, subtreeHeight)
	if err != nil {
		return State{}, err
	}

	if result.FirstSubtree != state.Root {
		return State{}, fmt.Errorf("gpu hashed the first subtree to %x, cpu to %x",
			result.FirstSubtree, state.Root)
	}

	for _, sibling := range result.Siblings {
		state.Root = HashPair(state.Root, sibling)
	}

	if result.Root != state.Root {
		return State{}, fmt.Errorf("gpu hashed the tree to %x, its siblings give %x",
			result.Root, state.Root)
	}

	state.Siblings = append(state.Siblings, result.Siblings...)

	return state, nil
}

// Close implements Hasher.
func (h *deviceHasher) Close() error {
	return h.worker.Close()
}
