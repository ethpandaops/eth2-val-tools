// Package gpu defines the contract between the key hashing code and the GPU backends
// (Metal, CUDA, OpenCL), and the registry that turns a --gpu selector into devices.
//
// The contract is expressed in plain keccak lanes and nodes. For a VRF tree a backend
// gets the absorbed VRF_SECRET block of secret batch 0 and a run of 36-byte nodes of
// one layer of the tree, for a leanXMSS key the public parameter and the seed of the
// key and a run of 18-byte nodes of level 10 of its tree. It returns these nodes. The
// caller verifies them on the CPU and hashes the levels above them.
package gpu

import (
	"context"
	"encoding/binary"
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

const (
	// MinSubtreeHeight is the smallest subtree a kernel thread hashes: the secrets of
	// 2^10 slots come from one SHAKE256 call, which a thread reads from start to end.
	MinSubtreeHeight = 10
	// MaxSubtreeHeight is the largest subtree a kernel thread hashes on its own stack.
	MaxSubtreeHeight = 16
	// TreeDepth is the depth of a VRF tree.
	TreeDepth = 32
	// NodeSize is the size of a tree node in bytes.
	NodeSize = 36
	// NodeLanes is the number of 64-bit lanes a device holds a node in: the node in
	// little-endian order, and 4 zero bytes at the end of the last lane.
	NodeLanes = 5
	// NodeBufferSize is the size in bytes of a node in a device buffer.
	NodeBufferSize = 8 * NodeLanes
)

// Node is a node of a VRF tree.
type Node = [NodeSize]byte

const (
	// XMSSNodeSize is the size of a node of the tree of a leanXMSS key in bytes.
	XMSSNodeSize = 18
	// XMSSNodeLanes is the number of 64-bit lanes a device holds such a node in: the
	// node in little-endian order, and 6 zero bytes at the end of the last lane.
	XMSSNodeLanes = 3
	// XMSSNodeBufferSize is the size in bytes of such a node in a device buffer.
	XMSSNodeBufferSize = 8 * XMSSNodeLanes
	// XMSSNodeLevel is the level of the nodes of an XMSSJob: each has 2^10 leaves,
	// one-time keys, below it.
	XMSSNodeLevel = 10
	// XMSSLayerNodes is the number of nodes of that level of the tree of 2^32 leaves.
	XMSSLayerNodes = 1 << 22
	// MaxXMSSNodes is the highest number of nodes of an XMSSJob: 2^22 leaves, a
	// buffer of 201 MiB.
	MaxXMSSNodes = 1 << 12
)

// XMSSNode is a node of the tree of a leanXMSS key.
type XMSSNode = [XMSSNodeSize]byte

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

// TreeJob asks for Count nodes of the layer at Height of the full VRF tree of a seed,
// from the node with the index First on: the roots of the subtrees over the slots
// First<<Height to (First+Count)<<Height - 1. Prefix holds keccak lanes 0..6 of the
// absorbed VRF_SECRET block of secret batch 0 (see vrf.KernelPrefix); the kernel XORs
// the index of a batch into lanes 5 and 6.
type TreeJob struct {
	Prefix [7]uint64
	Height int
	First  uint64
	Count  int
}

// TreeResult is the answer to a TreeJob: its Count nodes in order.
type TreeResult struct {
	Nodes []Node
}

// XMSSJob asks for Count nodes of level 10 of the tree of a leanXMSS key, from the node
// with the index First on: the roots of the subtrees over the leaves First<<10 to
// (First+Count)<<10 - 1, all of which are leaves of the key. Key holds the 18-byte
// public parameter of the key in lanes 0 to 2 and its 32-byte seed in lanes 3 to 6,
// little endian (see xmss.Tree.KernelKey).
type XMSSJob struct {
	Key   [7]uint64
	First uint32
	Count int
}

// XMSSResult is the answer to an XMSSJob: its Count nodes in order.
type XMSSResult struct {
	Nodes []XMSSNode
}

// Worker hashes layers of VRF trees and of leanXMSS keys on one opened device. Calls on
// one worker are safe from several goroutines and run one after the other.
type Worker interface {
	// Info describes the device the worker runs on.
	Info() Info
	// SubtreeHeight is the height of the subtrees one kernel thread hashes.
	SubtreeHeight() int
	// HashTree hashes the nodes of job, whose Height is at least SubtreeHeight. It
	// returns ctx.Err() when ctx is cancelled, and the worker stays usable afterwards.
	HashTree(ctx context.Context, job TreeJob) (*TreeResult, error)
	// HashXMSS hashes the nodes of job. It returns ctx.Err() when ctx is cancelled,
	// and the worker stays usable afterwards.
	HashXMSS(ctx context.Context, job XMSSJob) (*XMSSResult, error)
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

// ValidateSubtreeHeight checks that MinSubtreeHeight <= height <= MaxSubtreeHeight.
func ValidateSubtreeHeight(height int) error {
	if height < MinSubtreeHeight || height > MaxSubtreeHeight {
		return fmt.Errorf("invalid gpu subtree height %d: must be between %d and %d",
			height, MinSubtreeHeight, MaxSubtreeHeight)
	}

	return nil
}

// Layout is how a backend hashes a TreeJob: the subtree kernel writes the root of
// every subtree of the subtree height to level 0 of a node buffer, and the reduce
// kernel hashes each level into the next one behind it, up to the level of the job.
type Layout struct {
	// SubtreeHeight is the height of the subtrees of level 0.
	SubtreeHeight int
	// FirstSubtree is the index, in the layer at SubtreeHeight of the tree, of the
	// subtree whose root is node 0 of the buffer.
	FirstSubtree uint32
	// Offsets[k] is the node offset of level k in the buffer. Level k has
	// Subtrees()>>k nodes; the last level holds the nodes of the job.
	Offsets []uint64
	// Count is the number of nodes of the job, the nodes of the last level.
	Count uint64
}

// NewLayout validates job for a worker with the given subtree height and lays its node
// buffer out.
func NewLayout(job TreeJob, subtreeHeight int) (Layout, error) {
	if err := ValidateSubtreeHeight(subtreeHeight); err != nil {
		return Layout{}, err
	}

	if job.Height < subtreeHeight || job.Height > TreeDepth {
		return Layout{}, fmt.Errorf(
			"invalid layer height %d: must be between the subtree height %d and %d",
			job.Height, subtreeHeight, TreeDepth)
	}

	width := uint64(1) << (TreeDepth - job.Height)
	if job.Count < 1 || job.First >= width || uint64(job.Count) > width-job.First {
		return Layout{}, fmt.Errorf(
			"invalid nodes: %d from node %d on, the layer at height %d has %d",
			job.Count, job.First, job.Height, width)
	}

	top := job.Height - subtreeHeight
	layout := Layout{
		SubtreeHeight: subtreeHeight,
		FirstSubtree:  uint32(job.First << top),
		Offsets:       make([]uint64, top+1),
		Count:         uint64(job.Count),
	}

	for k := 1; k <= top; k++ {
		layout.Offsets[k] = layout.Offsets[k-1] + layout.Count<<(top-k+1)
	}

	return layout, nil
}

// NewXMSSLayout validates job and lays its node buffer out: the leaves of the job are
// level 0, with a subtree height of 0, and the nodes of the job level 10. FirstSubtree
// is the index of the first leaf.
func NewXMSSLayout(job XMSSJob) (Layout, error) {
	if job.Count < 1 || job.Count > MaxXMSSNodes {
		return Layout{}, fmt.Errorf("invalid number of leanXMSS nodes %d: must be between 1 and %d",
			job.Count, MaxXMSSNodes)
	}

	if job.First >= XMSSLayerNodes || uint32(job.Count) > XMSSLayerNodes-job.First {
		return Layout{}, fmt.Errorf(
			"invalid leanXMSS nodes: %d from node %d on, level %d has %d",
			job.Count, job.First, XMSSNodeLevel, XMSSLayerNodes)
	}

	layout := Layout{
		FirstSubtree: job.First << XMSSNodeLevel,
		Offsets:      make([]uint64, XMSSNodeLevel+1),
		Count:        uint64(job.Count),
	}

	for k := 1; k <= XMSSNodeLevel; k++ {
		layout.Offsets[k] = layout.Offsets[k-1] + layout.Count<<(XMSSNodeLevel-k+1)
	}

	return layout, nil
}

// Top is the number of levels above level 0.
func (l Layout) Top() int {
	return len(l.Offsets) - 1
}

// Subtrees is the number of nodes of level 0.
func (l Layout) Subtrees() uint64 {
	return l.Count << l.Top()
}

// Level returns the node offset and the number of nodes of level k.
func (l Layout) Level(k int) (offset, count uint64) {
	return l.Offsets[k], l.Subtrees() >> k
}

// Nodes is the number of nodes of the buffer: all levels.
func (l Layout) Nodes() uint64 {
	return l.Offsets[l.Top()] + l.Count
}

// Part is a run of subtrees of level 0 that one launch of the subtree kernel hashes.
type Part struct {
	Base  uint32 // node offset of the first subtree of the part
	Count uint32
}

// MinPartSubtrees is the smallest number of subtrees worth a launch of their own. A
// launch takes at least as long as one kernel thread needs for its subtree, however
// few threads it has, so a job is only split when its parts stay well above that.
const MinPartSubtrees = 1 << 14

// MinPartXMSSLeaves is the smallest number of leaves of a leanXMSS key worth a launch of
// their own: a thread hashes one leaf, which is much less than a subtree of a VRF tree.
const MinPartXMSSLeaves = 1 << 18

// Parts splits the subtrees of level 0 into at most n launches of at least minSize
// subtrees, which bounds the time of one launch and lets a job stop between them. A
// job of less than twice minSize subtrees is one launch.
func (l Layout) Parts(n int, minSize uint64) []Part {
	subtrees := l.Subtrees()
	count := min(uint64(n), max(subtrees/max(minSize, 1), 1))
	size := (subtrees + count - 1) / count
	parts := make([]Part, 0, count)

	for base := uint64(0); base < subtrees; base += size {
		parts = append(parts, Part{Base: uint32(base), Count: uint32(min(size, subtrees-base))})
	}

	return parts
}

// NodeFromLanes returns the node a device holds in the first NodeLanes lanes.
func NodeFromLanes(lanes []uint64) Node {
	var (
		buffer [NodeBufferSize]byte
		node   Node
	)

	for i, lane := range lanes[:NodeLanes] {
		binary.LittleEndian.PutUint64(buffer[8*i:], lane)
	}

	copy(node[:], buffer[:])

	return node
}

// NodesFromBuffer returns the nodes a device buffer holds: NodeBufferSize bytes each,
// the node first.
func NodesFromBuffer(buffer []byte) []Node {
	nodes := make([]Node, len(buffer)/NodeBufferSize)

	for i := range nodes {
		copy(nodes[i][:], buffer[i*NodeBufferSize:])
	}

	return nodes
}

// XMSSNodeFromLanes returns the leanXMSS node a device holds in the first
// XMSSNodeLanes lanes.
func XMSSNodeFromLanes(lanes []uint64) XMSSNode {
	var (
		buffer [XMSSNodeBufferSize]byte
		node   XMSSNode
	)

	for i, lane := range lanes[:XMSSNodeLanes] {
		binary.LittleEndian.PutUint64(buffer[8*i:], lane)
	}

	copy(node[:], buffer[:])

	return node
}

// XMSSNodesFromBuffer returns the leanXMSS nodes a device buffer holds:
// XMSSNodeBufferSize bytes each, the node first.
func XMSSNodesFromBuffer(buffer []byte) []XMSSNode {
	nodes := make([]XMSSNode, len(buffer)/XMSSNodeBufferSize)

	for i := range nodes {
		copy(nodes[i][:], buffer[i*XMSSNodeBufferSize:])
	}

	return nodes
}
