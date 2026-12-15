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
	"fmt"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

const (
	// prefixLanes is the number of 32-bit words of a job prefix: 7 lanes, 2 each.
	prefixLanes = 14
	// nodeLanes is the number of 32-bit words of a node: 5 lanes, 2 each.
	nodeLanes = 2 * gpu.NodeLanes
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

// nodeFromLanes converts the first 10 words, a node as the shader stores it (the 5
// little-endian lanes of the node, interleaved), into the 40 bytes of the node.
func nodeFromLanes(words []uint32) gpu.Node {
	var lanes [gpu.NodeLanes]uint64
	for lane := range lanes {
		lanes[lane] = deinterleave(words[2*lane], words[2*lane+1])
	}

	return gpu.NodeFromLanes(lanes[:])
}

// resultFromLanes converts what the launcher returns for a job of count nodes into the
// result of the job. words holds the count nodes in order.
func resultFromLanes(words []uint32, count int) (*gpu.TreeResult, error) {
	if count < 1 || len(words) != nodeLanes*count {
		return nil, fmt.Errorf("metal returned %d words for %d nodes, want %d",
			len(words), count, nodeLanes*count)
	}

	result := &gpu.TreeResult{Nodes: make([]gpu.Node, count)}

	for i := range result.Nodes {
		result.Nodes[i] = nodeFromLanes(words[nodeLanes*i:])
	}

	return result, nil
}
