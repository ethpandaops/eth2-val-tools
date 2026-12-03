// Package metal is the GPU backend for Apple's Metal. It needs a macOS build with
// cgo; every other build gets a provider that says so.
//
// The shader (vrf.metal) is a hand-written port of the VRF tree kernel for GPUs
// without fast 64-bit integers: every 64-bit keccak lane is split into the 32-bit
// word of its even bits and the 32-bit word of its odd bits ("interleaved lanes"),
// so that a 64-bit rotation becomes two 32-bit rotations. The shader takes its input
// and returns its nodes in that form; this file converts between it and the plain
// lanes and nodes of the gpu contract.
package metal

import (
	"encoding/binary"
	"fmt"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

const (
	// prefixLanes is the number of 32-bit words of a job prefix: 7 lanes, 2 each.
	prefixLanes = 14
	// nodeLanes is the number of 32-bit words of a node: 4 lanes, 2 each.
	nodeLanes = 8
)

// interleave splits v into the word of its even bits (bit i is bit 2i of v) and the
// word of its odd bits (bit i is bit 2i+1 of v).
func interleave(v uint64) (even, odd uint32) {
	for i := range 32 {
		even |= uint32(v>>(2*i)&1) << i
		odd |= uint32(v>>(2*i+1)&1) << i
	}

	return even, odd
}

// deinterleave is the inverse of interleave.
func deinterleave(even, odd uint32) (v uint64) {
	for i := range 32 {
		v |= uint64(even>>i&1) << (2 * i)
		v |= uint64(odd>>i&1) << (2*i + 1)
	}

	return v
}

// prefixToLanes converts the prefix of a gpu.TreeJob into the input of the shader:
// lane i becomes the words 2i (even bits) and 2i+1 (odd bits).
func prefixToLanes(prefix [7]uint64) [prefixLanes]uint32 {
	var lanes [prefixLanes]uint32
	for i, lane := range prefix {
		lanes[2*i], lanes[2*i+1] = interleave(lane)
	}

	return lanes
}

// nodeFromLanes converts the first 8 words, a node as the shader stores it (the 4
// little-endian lanes of the digest, interleaved), into the 32 bytes of the node.
func nodeFromLanes(words []uint32) [32]byte {
	var node [32]byte
	for lane := range nodeLanes / 2 {
		binary.LittleEndian.PutUint64(node[8*lane:],
			deinterleave(words[2*lane], words[2*lane+1]))
	}

	return node
}

// resultFromLanes converts what the launcher returns for a tree with top levels
// above the subtrees into the result of the job. words holds top+2 nodes: the root
// of the first subtree, node 1 of each of the top levels from the bottom up, and the
// root of the tree.
func resultFromLanes(words []uint32, top int) (*gpu.TreeResult, error) {
	if top < 0 || len(words) != nodeLanes*(top+2) {
		return nil, fmt.Errorf("metal returned %d words for %d levels, want %d",
			len(words), top, nodeLanes*(top+2))
	}

	result := &gpu.TreeResult{
		FirstSubtree: nodeFromLanes(words),
		Siblings:     make([][32]byte, top),
		Root:         nodeFromLanes(words[nodeLanes*(top+1):]),
	}

	for k := range result.Siblings {
		result.Siblings[k] = nodeFromLanes(words[nodeLanes*(k+1):])
	}

	return result, nil
}
