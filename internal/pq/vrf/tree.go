// Package vrf implements leanVRF, the SHAKE256 Merkle tree behind a validator's VRF
// key: the tree specification, a CPU hasher, and a hasher that runs on a GPU worker and
// verifies its result on the CPU.
//
// The tree has depth 32, one leaf per slot. Every value is 40 bytes, and SHAKE256_40 is
// the first 40 bytes of SHAKE256 (i, b and j as 8 little-endian bytes, h as 1 byte):
//
//	secret batch b   SHAKE256("VRF_SECRET" | seed | b) read to 1024 * 40 bytes
//	secret i         the 40 bytes at 40 * (i mod 1024) of secret batch i / 1024
//	leaf i           SHAKE256_40("VRF_LEAF" | secret i | i)
//	node             SHAKE256_40(left | right)
//	surrogate        SHAKE256_40("VRF_SURROGATE" | seed | j | h)
//
// A key is built over a range of slots. The full range is the default ERC-8519
// lifetime. In a key pruned to a smaller range, the node at height h and index j
// that has no slot of the range below it is a surrogate, so the root depends on the
// range.
//
// What is stored of a key is its root and its cache, as leanVM encodes it: the range
// and the nodes of one layer of the tree, from which a validator client rebuilds the
// key without hashing the range.
package vrf

import (
	"context"
	"crypto/sha3"
	"encoding/binary"
	"fmt"
	"math/bits"
	"runtime"
	"sync/atomic"

	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

const (
	// TreeDepth is the depth of a VRF tree: 2^32 slots.
	TreeDepth = 32
	// ValueSize is the size in bytes of a secret, a leaf, a node and a root.
	ValueSize = 40
	// BatchHeight is the height of the subtree whose secrets come from one SHAKE256
	// call.
	BatchHeight = 10

	batchSize = 1 << BatchHeight
	// cacheHeaderSize is the size of the range a cache starts with: the first and the
	// last slot, 4 little-endian bytes each.
	cacheHeaderSize = 8

	secretDomain    = "VRF_SECRET"
	leafDomain      = "VRF_LEAF"
	surrogateDomain = "VRF_SURROGATE"

	// shakePad is the byte after the input of a SHAKE256 block: the domain bits of
	// SHAKE and the first bit of the padding.
	shakePad = 0x1f
)

// Value is a secret, a leaf, a node or a root of a VRF tree.
type Value = [ValueSize]byte

// Key is what is stored of the VRF key of a seed over a range of slots.
type Key struct {
	// Root is the root of the tree.
	Root Value
	// Cache is the cache of the key as leanVM's CacheBytes encodes it: the first and
	// the last slot of the range, 4 little-endian bytes each, then the nodes of the
	// layer at LayerHeight that have a slot of the range below them. It holds no
	// secret.
	Cache []byte
}

// shake40 is SHAKE256_40 of data. The state does not escape, so the compiler keeps it on
// the stack.
func shake40(data []byte) (out Value) {
	h := sha3.NewSHAKE256()
	// SHAKE: Write and Read never return an error.
	_, _ = h.Write(data)
	_, _ = h.Read(out[:])

	return out
}

// secretBatch reads the secrets of the slots batch<<10 to batch<<10 + 1023.
func secretBatch(seed *[32]byte, batch uint64, out *[batchSize * ValueSize]byte) {
	var buf [len(secretDomain) + 40]byte

	n := copy(buf[:], secretDomain)
	n += copy(buf[n:], seed[:])
	binary.LittleEndian.PutUint64(buf[n:], batch)

	h := sha3.NewSHAKE256()
	// SHAKE: Write and Read never return an error.
	_, _ = h.Write(buf[:])
	_, _ = h.Read(out[:])
}

// Secret is the secret of a slot: the 40 bytes at 40 * (slot mod 1024) of
// SHAKE256("VRF_SECRET" | seed | le64(slot / 1024)).
func Secret(seed [32]byte, slot uint64) Value {
	var stream [batchSize * ValueSize]byte

	secretBatch(&seed, slot>>BatchHeight, &stream)

	at := ValueSize * (slot & (batchSize - 1))

	return Value(stream[at : at+ValueSize])
}

// Leaf is the leaf of a slot with the given secret:
// SHAKE256_40("VRF_LEAF" | secret | le64(slot)).
func Leaf(secret Value, slot uint64) Value {
	var buf [len(leafDomain) + ValueSize + 8]byte

	n := copy(buf[:], leafDomain)
	n += copy(buf[n:], secret[:])
	binary.LittleEndian.PutUint64(buf[n:], slot)

	return shake40(buf[:])
}

// HashPair is the parent of two nodes: SHAKE256_40(left | right).
func HashPair(left, right Value) Value {
	var buf [2 * ValueSize]byte

	copy(buf[:ValueSize], left[:])
	copy(buf[ValueSize:], right[:])

	return shake40(buf[:])
}

// Surrogate is the node at the given height and index of a pruned key that has no slot
// of the range below it: SHAKE256_40("VRF_SURROGATE" | seed | le64(index) | height).
func Surrogate(seed [32]byte, height int, index uint64) Value {
	var buf [len(surrogateDomain) + 41]byte

	n := copy(buf[:], surrogateDomain)
	n += copy(buf[n:], seed[:])
	binary.LittleEndian.PutUint64(buf[n:], index)
	buf[n+8] = byte(height)

	return shake40(buf[:])
}

// Subtree is the node at the given height and index of the full tree of seed: the root
// of the 2^height slots from index<<height on. It hashes on the calling goroutine.
func Subtree(seed [32]byte, height int, index uint64) (Value, error) {
	if height < 0 || height > TreeDepth || index>>(TreeDepth-height) != 0 {
		return Value{}, fmt.Errorf("no node %d at height %d of a VRF tree", index, height)
	}

	t := tree{seed: seed, first: 0, last: 1<<TreeDepth - 1}

	return t.node(height, index), nil
}

// LayerHeight is the height of the layer the cache of a key over slots holds: half the
// height of the smallest subtree that has room for the range, rounded up.
func LayerHeight(slots pq.Range) int {
	return (bits.Len64(slots.Size()-1) + 1) / 2
}

// CacheSize is the length in bytes of the cache of a key over slots.
func CacheSize(slots pq.Range) int {
	height := LayerHeight(slots)

	return cacheHeaderSize + ValueSize*int(slots.Last>>height-slots.First>>height+1)
}

// KernelPrefix returns the first 7 little-endian lanes of the 56-byte block
// "VRF_SECRET" | seed | le64(0) | 0x1f, the absorbed input of secret batch 0 and the
// input of gpu.TreeJob.
func KernelPrefix(seed [32]byte) [7]uint64 {
	var block [56]byte

	n := copy(block[:], secretDomain)
	n += copy(block[n:], seed[:])
	block[n+8] = shakePad

	var prefix [7]uint64
	for i := range prefix {
		prefix[i] = binary.LittleEndian.Uint64(block[8*i:])
	}

	return prefix
}

// ComputeKey hashes the key of seed over slots on all CPU cores. It returns ctx.Err()
// when ctx is cancelled.
func ComputeKey(ctx context.Context, seed [32]byte, slots pq.Range) (Key, error) {
	if err := slots.Validate(); err != nil {
		return Key{}, err
	}

	t := newTree(seed, slots)

	layer, err := t.layer(ctx)
	if err != nil {
		return Key{}, err
	}

	return t.key(layer), nil
}

// tree is the tree of a seed pruned to the slots first to last, both included.
type tree struct {
	seed        [32]byte
	first, last uint64
}

func newTree(seed [32]byte, slots pq.Range) *tree {
	return &tree{seed: seed, first: uint64(slots.First), last: uint64(slots.Last)}
}

// slots is the range of the tree.
func (t *tree) slots() pq.Range {
	return pq.Range{First: uint32(t.first), Last: uint32(t.last)}
}

// outside reports whether the node at height and index has no slot of the range below
// it.
func (t *tree) outside(height int, index uint64) bool {
	return (index+1)<<height <= t.first || index<<height > t.last
}

// node is the node at height and index, hashed on the calling goroutine.
func (t *tree) node(height int, index uint64) Value {
	if t.outside(height, index) {
		return Surrogate(t.seed, height, index)
	}

	if height > BatchHeight {
		return HashPair(t.node(height-1, 2*index), t.node(height-1, 2*index+1))
	}

	var leaves [batchSize]Value

	t.batchLeaves(index>>(BatchHeight-height), &leaves)

	return t.fold(&leaves, height, index)
}

// batchLeaves hashes the leaves of the slots batch<<10 to batch<<10 + 1023.
func (t *tree) batchLeaves(batch uint64, leaves *[batchSize]Value) {
	var stream [batchSize * ValueSize]byte

	secretBatch(&t.seed, batch, &stream)

	for i := range leaves {
		leaves[i] = Leaf(Value(stream[ValueSize*i:ValueSize*(i+1)]), batch<<BatchHeight|uint64(i))
	}
}

// fold is the node at height and index, at most BatchHeight, above the leaves of its
// secret batch.
func (t *tree) fold(leaves *[batchSize]Value, height int, index uint64) Value {
	if t.outside(height, index) {
		return Surrogate(t.seed, height, index)
	}

	if height == 0 {
		return leaves[index&(batchSize-1)]
	}

	return HashPair(t.fold(leaves, height-1, 2*index), t.fold(leaves, height-1, 2*index+1))
}

// layer hashes the nodes of the cached layer that have a slot of the range below them,
// on all CPU cores. The work is handed out in chunks: one node of the layer, or all its
// nodes above one secret batch when the layer is below BatchHeight. Cancellation is
// checked once per chunk.
func (t *tree) layer(ctx context.Context) ([]Value, error) {
	height := LayerHeight(t.slots())
	base := t.first >> height
	nodes := make([]Value, t.last>>height-base+1)

	chunkHeight := max(height, BatchHeight)
	firstChunk := t.first >> chunkHeight
	chunks := t.last>>chunkHeight - firstChunk + 1

	var next atomic.Uint64

	g, gctx := errgroup.WithContext(ctx)

	for range min(uint64(runtime.GOMAXPROCS(0)), chunks) {
		g.Go(func() error {
			for {
				chunk := next.Add(1) - 1
				if chunk >= chunks {
					return nil
				}

				if err := gctx.Err(); err != nil {
					return err
				}

				t.chunk(height, firstChunk+chunk, nodes, base)
			}
		})
	}

	if err := g.Wait(); err != nil {
		return nil, err
	}

	return nodes, nil
}

// chunk hashes the nodes of the layer at height below the node at index of the chunk
// height, max(height, BatchHeight), and stores those of the range in nodes, whose first
// node has the index base.
func (t *tree) chunk(height int, index uint64, nodes []Value, base uint64) {
	if height >= BatchHeight {
		nodes[index-base] = t.node(height, index)

		return
	}

	var leaves [batchSize]Value

	t.batchLeaves(index, &leaves)

	shift := BatchHeight - height

	for j := max(index<<shift, base); j < (index+1)<<shift && j-base < uint64(len(nodes)); j++ {
		nodes[j-base] = t.fold(&leaves, height, j)
	}
}

// key hashes the levels above the cached layer, given the nodes of the layer that have
// a slot of the range below them.
func (t *tree) key(layer []Value) Key {
	slots := t.slots()
	height := LayerHeight(slots)

	cache := make([]byte, 0, CacheSize(slots))
	cache = binary.LittleEndian.AppendUint32(cache, slots.First)
	cache = binary.LittleEndian.AppendUint32(cache, slots.Last)

	for i := range layer {
		cache = append(cache, layer[i][:]...)
	}

	level := layer

	for z := height + 1; z <= TreeDepth; z++ {
		base := t.first >> (z - 1)
		child := func(index uint64) Value {
			if index < base || index-base >= uint64(len(level)) {
				return Surrogate(t.seed, z-1, index)
			}

			return level[index-base]
		}

		lo, hi := t.first>>z, t.last>>z
		parents := make([]Value, hi-lo+1)

		for j := lo; j <= hi; j++ {
			parents[j-lo] = HashPair(child(2*j), child(2*j+1))
		}

		level = parents
	}

	return Key{Root: level[0], Cache: cache}
}

// KeystoreCache verifies the native cache and exports its public layer with the
// ERC-8519 version, level and both authenticated range endpoints.
func KeystoreCache(cache []byte, root Value, seed [32]byte, slots pq.Range) ([]byte, error) {
	if _, ok := slots.LogLifetime(); !ok || len(cache) != CacheSize(slots) ||
		binary.LittleEndian.Uint32(cache[:4]) != 0 || binary.LittleEndian.Uint32(cache[4:8]) != slots.Last {
		return nil, fmt.Errorf("VRF cache range or length differs from the keystore")
	}
	if err := verifyKeystoreCache(cache, root, seed, slots); err != nil {
		return nil, err
	}
	return append([]byte{1, byte(LayerHeight(slots))}, cache...), nil
}
