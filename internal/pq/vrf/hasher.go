package vrf

import (
	"context"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// Hasher hashes VRF keys. A hasher is used by one goroutine at a time.
type Hasher interface {
	// Name says where the keys are hashed, for log lines.
	Name() string
	// UsesCPU reports whether hashing saturates the CPU cores; the generator then
	// does not build leanXMSS keys at the same time.
	UsesCPU() bool
	// Key hashes the key of seed over slots.
	Key(ctx context.Context, seed [32]byte, slots pq.Range) (Key, error)
	// Close releases what the hasher holds.
	Close() error
}

type cpuHasher struct{}

var _ Hasher = (*cpuHasher)(nil)

// NewCPUHasher returns the hasher that hashes keys on all CPU cores.
func NewCPUHasher() Hasher {
	return &cpuHasher{}
}

// Name implements Hasher.
func (*cpuHasher) Name() string {
	return "cpu"
}

// UsesCPU implements Hasher.
func (*cpuHasher) UsesCPU() bool {
	return true
}

// Key implements Hasher.
func (*cpuHasher) Key(ctx context.Context, seed [32]byte, slots pq.Range) (Key, error) {
	return ComputeKey(ctx, seed, slots)
}

// Close implements Hasher.
func (*cpuHasher) Close() error {
	return nil
}
