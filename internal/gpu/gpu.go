// Package gpu defines the contract between the VRF tree hashing code and the GPU
// backends (Metal, CUDA, OpenCL), and the registry that turns a --gpu selector into
// devices.
//
// The contract is expressed in plain keccak lanes and 32-byte nodes: a backend gets
// the absorbed VRF_SECRET block of leaf 0 and a tree depth, and returns the nodes the
// caller needs to verify the result on the CPU and to store the tree state.
package gpu

import (
	"context"
	"fmt"

	"github.com/sirupsen/logrus"
)

// Backend identifies a device provider.
type Backend string

// The backends a build can provide.
const (
	BackendMetal  Backend = "metal"
	BackendCUDA   Backend = "cuda"
	BackendOpenCL Backend = "opencl"
)

// MaxSubtreeHeight is the largest subtree a kernel thread hashes on its own stack.
const MaxSubtreeHeight = 16

// Info describes a device.
type Info struct {
	Backend Backend
	Index   int    // index within the backend
	Name    string // as the backend reports it
	Vendor  string // as the backend reports it, "" if unknown
	Memory  uint64 // bytes, 0 if unknown
}

// ID returns the selector of the device, "<backend>:<index>" (for example "cuda:0").
func (i Info) ID() string {
	return fmt.Sprintf("%s:%d", i.Backend, i.Index)
}

// Options tune a worker. Zero values select the backend's defaults.
type Options struct {
	SubtreeHeight int // 0: the backend's default
}

// TreeJob asks for the top of one VRF tree. Prefix holds keccak lanes 0..6 of the
// absorbed VRF_SECRET block for leaf index 0 (see vrf.KernelPrefix); the kernel XORs
// the leaf index into lanes 5 and 6.
type TreeJob struct {
	Prefix [7]uint64
	Depth  int
}

// TreeResult is the answer to a TreeJob. FirstSubtree is the root of the leftmost
// subtree of height Worker.SubtreeHeight(); Siblings[k] is the node at index 1 of
// level SubtreeHeight()+k (len == Depth-SubtreeHeight()); Root is the tree root.
type TreeResult struct {
	FirstSubtree [32]byte
	Siblings     [][32]byte
	Root         [32]byte
}

// Worker hashes VRF trees on one opened device. HashTree calls on one worker are
// safe from several goroutines and run one after the other.
type Worker interface {
	// Info describes the device the worker runs on.
	Info() Info
	// SubtreeHeight is the height of the subtrees one kernel thread hashes.
	SubtreeHeight() int
	// HashTree hashes the tree of job. It returns ctx.Err() when ctx is cancelled,
	// and the worker stays usable afterwards.
	HashTree(ctx context.Context, job TreeJob) (*TreeResult, error)
	// Close releases the device. No call is allowed after it.
	Close() error
}

// Device is a GPU that can be opened for hashing.
type Device interface {
	// Info describes the device.
	Info() Info
	// Open prepares the device (loads or builds the kernel) and returns its worker.
	Open(ctx context.Context, log logrus.FieldLogger, opts Options) (Worker, error)
}

// Provider enumerates the devices of one backend.
type Provider interface {
	// Backend names the backend.
	Backend() Backend
	// Available returns nil, or why the backend cannot be used in this build or on
	// this machine.
	Available() error
	// Devices lists the devices of the backend.
	Devices(ctx context.Context) ([]Device, error)
}

// ValidateSubtreeHeight checks that 1 <= height <= min(MaxSubtreeHeight, depth).
func ValidateSubtreeHeight(height, depth int) error {
	if depth < 1 {
		return fmt.Errorf("invalid tree depth %d", depth)
	}

	if height < 1 || height > min(MaxSubtreeHeight, depth) {
		return fmt.Errorf("invalid gpu subtree height %d: must be between 1 and %d",
			height, min(MaxSubtreeHeight, depth))
	}

	return nil
}
