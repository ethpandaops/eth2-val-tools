package vrf

import "context"

// Hasher hashes VRF trees. A hasher is used by one goroutine at a time.
type Hasher interface {
	// Name says where the trees are hashed, for log lines.
	Name() string
	// UsesCPU reports whether hashing saturates the CPU cores; the generator then
	// does not build leanXMSS keys at the same time.
	UsesCPU() bool
	// TreeState hashes the tree of seed with the given depth.
	TreeState(ctx context.Context, seed [32]byte, depth int) (State, error)
	// Close releases what the hasher holds.
	Close() error
}

type cpuHasher struct{}

var _ Hasher = (*cpuHasher)(nil)

// NewCPUHasher returns the hasher that hashes trees on all CPU cores.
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

// TreeState implements Hasher.
func (*cpuHasher) TreeState(ctx context.Context, seed [32]byte, depth int) (State, error) {
	return ComputeState(ctx, seed, depth)
}

// Close implements Hasher.
func (*cpuHasher) Close() error {
	return nil
}
