package xmss

import (
	"context"
	"crypto/sha3"
	"encoding/binary"
	"fmt"
	"runtime"
	"sync/atomic"

	legacysha3 "golang.org/x/crypto/sha3"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// This file is leanXMSS key generation without leanVM: the tree of a key, hashed here.
// leanVM builds a key in one call on one thread, which takes more than a day for the key
// over all leaves. Here the nodes of level 10 of the tree, which are all a key stores,
// are hashed one by one, so that they can be hashed on all cores or on a GPU, be stored
// as they come and be continued after a stop. The tests compare the keys with leanVM's.
//
// The scheme (n = 20 bytes, P the public parameter, S the seed, A a 22-byte address):
//
//	Th(P, A, x)       the first n bytes of Keccak-256(P | A | x)
//	P | SK.prf        SHAKE256("leanXMSS" | 0^4 | BE32(first) | BE32(last) | A(KEYS) | S)
//	chain starts e    SHAKE256(P | A(WOTS_PRF, e) | S) read to 80 n bytes, n per chain
//	chain step        Th(P, A(CHAIN, e, chain, step), value), 3 steps per chain
//	leaf e            Th(P, A(WOTS_PK, e), the 80 chain ends)
//	node              Th(P, A(TREE, 0, level, index), left | right)
//	surrogate         the first n bytes of SHAKE256(P | A(SURROGATE, 0, level, index) | S)
//
// A leaf or node that has no leaf of the range of the key below it is a surrogate.

const (
	// NodeSize is the length in bytes of a leaf and of a node of the tree.
	NodeSize = cacheNodeSize
	// CacheLevel is the level of the tree a key stores: a node of it has 2^10 leaves
	// below it.
	CacheLevel = cacheLevel
	// TreeHeight is the height of the tree: 2^32 leaves.
	TreeHeight = 32

	paramSize = 20
	adrsSize  = 22
	// prefixSize is the length of P | A, after which the values of Th start.
	prefixSize = paramSize + adrsSize
	// wotsChains is the number of hash chains of a one-time key, wotsSteps the number
	// of steps of a chain.
	wotsChains = 80
	wotsSteps  = 3

	seedTag = "leanXMSS"
)

// The types of an address.
const (
	adrsChain     = 0
	adrsWOTSPK    = 1
	adrsTree      = 2
	adrsWOTSPRF   = 5
	adrsSurrogate = 8
	adrsKeys      = 9
)

// Node is a leaf or a node of the tree of a key.
type Node = [NodeSize]byte

// Key is what is stored of the leanXMSS key of a seed over a range of leaves.
type Key struct {
	// PublicKey is the public parameter, then the root of the tree (P || root).
	PublicKey [PublicKeySize]byte
	// Cache is the tree cache of the key as leanVM's CacheBytes encodes it, CacheSize
	// bytes: the first and the last leaf of the range, 4 little-endian bytes each,
	// then the nodes of CacheLevel that have a leaf of the range below them.
	Cache []byte
}

// adrs is the compressed address at layer 0 and tree 0:
// 0 (1) | 0 (8) | type (1) | keypair (4) | word2 (4) | word3 (4), big endian.
func adrs(typ byte, keypair, word2, word3 uint32) (a [adrsSize]byte) {
	a[9] = typ
	binary.BigEndian.PutUint32(a[10:], keypair)
	binary.BigEndian.PutUint32(a[14:], word2)
	binary.BigEndian.PutUint32(a[18:], word3)

	return a
}

// th is Th(P, A, x) of the buffer P | A | x, whose first prefixSize bytes it fills. The
// state does not escape, so the compiler keeps it on the stack.
func th(param *[paramSize]byte, a [adrsSize]byte, buf []byte) (out Node) {
	copy(buf, param[:])
	copy(buf[paramSize:], a[:])

	var digest [32]byte

	h := legacysha3.NewLegacyKeccak256()
	// hash.Hash: Write never returns an error.
	_, _ = h.Write(buf)
	h.Sum(digest[:0])

	copy(out[:], digest[:])

	return out
}

// Tree is the tree of the leanXMSS key of a seed over a range of leaves.
type Tree struct {
	seed   [32]byte
	leaves pq.Range
	param  [paramSize]byte
}

// NewTree derives the public parameter of the key of seed over leaves.
func NewTree(seed [32]byte, leaves pq.Range) (*Tree, error) {
	if _, err := leaves.XMSSLogLifetime(); err != nil {
		return nil, err
	}

	t := &Tree{seed: seed, leaves: leaves}

	var prefix [paramSize]byte

	copy(prefix[:], seedTag)
	binary.BigEndian.PutUint32(prefix[12:], leaves.First)
	binary.BigEndian.PutUint32(prefix[16:], leaves.Last)

	a := adrs(adrsKeys, 0, 0, 0)

	h := sha3.NewSHAKE256()
	// SHAKE: Write and Read never return an error.
	_, _ = h.Write(prefix[:])
	_, _ = h.Write(a[:])
	_, _ = h.Write(seed[:])
	_, _ = h.Read(t.param[:])

	return t, nil
}

// PublicParameter returns the public parameter derived by NewTree without hashing any leaves.
func (t *Tree) PublicParameter() Node { return t.param }

// Leaves is the range of leaves of the key.
func (t *Tree) Leaves() pq.Range {
	return t.leaves
}

// CacheNodes returns the index of the first node of CacheLevel that has a leaf of the
// range below it, and the number of such nodes: the nodes of the cache of the key.
func (t *Tree) CacheNodes() (first uint32, count int) {
	return CacheNodes(t.leaves)
}

// WholeNodes returns the index of the first node of CacheLevel whose leaves are all in
// the range, and the number of such nodes, which may be 0. The nodes of the cache that
// are not whole are its first, its last or both.
func (t *Tree) WholeNodes() (first uint32, count int) {
	return WholeNodes(t.leaves)
}

// CacheNodes returns the index of the first node of CacheLevel that has a leaf of
// leaves below it, and the number of such nodes: the nodes of the cache of a key over
// leaves.
func CacheNodes(leaves pq.Range) (first uint32, count int) {
	first = leaves.First >> CacheLevel

	return first, int(leaves.Last>>CacheLevel-first) + 1
}

// WholeNodes returns the index of the first node of CacheLevel whose leaves are all in
// leaves, and the number of such nodes, which may be 0: the nodes a GPU hashes.
func WholeNodes(leaves pq.Range) (first uint32, count int) {
	first, count = CacheNodes(leaves)
	end := uint64(first) + uint64(count)

	if leaves.First != first<<CacheLevel {
		first++
	}

	if uint64(leaves.Last)+1 != end<<CacheLevel {
		end--
	}

	return first, int(max(end, uint64(first)) - uint64(first))
}

// KernelKey returns the public parameter and the seed as little-endian lanes, the
// input of gpu.XMSSJob: the parameter in lanes 0 to 2, the seed in lanes 3 to 6.
func (t *Tree) KernelKey() [7]uint64 {
	var block [56]byte

	copy(block[:], t.param[:])
	copy(block[24:], t.seed[:])

	var key [7]uint64
	for i := range key {
		key[i] = binary.LittleEndian.Uint64(block[8*i:])
	}

	return key
}

// TreeFromKernelKey returns the tree with the public parameter and the seed of key, as
// KernelKey returns them, whose leaves are all leaves of the key: the tree a GPU kernel
// hashes nodes of, which knows the public parameter but not the range it comes from.
func TreeFromKernelKey(key [7]uint64) *Tree {
	var block [56]byte
	for i, lane := range key {
		binary.LittleEndian.PutUint64(block[8*i:], lane)
	}

	t := &Tree{leaves: pq.FullRange}

	copy(t.param[:], block[:])
	copy(t.seed[:], block[24:])

	return t
}

// outside reports whether the node at level and index has no leaf of the range below
// it.
func (t *Tree) outside(level int, index uint32) bool {
	return (uint64(index)+1)<<level <= uint64(t.leaves.First) ||
		uint64(index)<<level > uint64(t.leaves.Last)
}

// surrogate is the node at level and index of a key that has no leaf of its range below
// that node.
func (t *Tree) surrogate(level int, index uint32) (out Node) {
	a := adrs(adrsSurrogate, 0, uint32(level), index)

	h := sha3.NewSHAKE256()
	// SHAKE: Write and Read never return an error.
	_, _ = h.Write(t.param[:])
	_, _ = h.Write(a[:])
	_, _ = h.Write(t.seed[:])
	_, _ = h.Read(out[:])

	return out
}

// Leaf is the leaf with the index e, the public key of its one-time key, whether e is
// in the range of the key or not.
func (t *Tree) Leaf(e uint32) Node {
	// The buffer of the leaf: P | A | the 80 chain ends. The starts of the chains are
	// read into the place of the ends and walked there.
	var buf [prefixSize + wotsChains*NodeSize]byte

	a := adrs(adrsWOTSPRF, e, 0, 0)

	h := sha3.NewSHAKE256()
	// SHAKE: Write and Read never return an error.
	_, _ = h.Write(t.param[:])
	_, _ = h.Write(a[:])
	_, _ = h.Write(t.seed[:])
	_, _ = h.Read(buf[prefixSize:])

	var step [prefixSize + NodeSize]byte

	for chain := range uint32(wotsChains) {
		value := buf[prefixSize+chain*NodeSize:][:NodeSize]

		for at := range uint32(wotsSteps) {
			copy(step[prefixSize:], value)

			next := th(&t.param, adrs(adrsChain, e, chain, at), step[:])

			copy(value, next[:])
		}
	}

	return th(&t.param, adrs(adrsWOTSPK, e, 0, 0), buf[:])
}

// Node is the node at level and index of the tree of the key, at most CacheLevel: the
// hash of its two children, a leaf at level 0, and a surrogate when no leaf of the range
// is below it. It hashes on the calling goroutine.
func (t *Tree) Node(level int, index uint32) (Node, error) {
	if level < 0 || level > CacheLevel || uint64(index)>>(TreeHeight-level) != 0 {
		return Node{}, fmt.Errorf("no node %d at level %d of the lower tree of a leanXMSS key",
			index, level)
	}

	return t.node(level, index), nil
}

func (t *Tree) node(level int, index uint32) Node {
	if t.outside(level, index) {
		return t.surrogate(level, index)
	}

	if level == 0 {
		return t.Leaf(index)
	}

	return t.parent(level, index, t.node(level-1, 2*index), t.node(level-1, 2*index+1))
}

// parent is the node at level and index above its two children.
func (t *Tree) parent(level int, index uint32, left, right Node) Node {
	var buf [prefixSize + 2*NodeSize]byte

	copy(buf[prefixSize:], left[:])
	copy(buf[prefixSize+NodeSize:], right[:])

	return th(&t.param, adrs(adrsTree, 0, uint32(level), index), buf[:])
}

// Key hashes the levels above CacheLevel, given the nodes of the cache: the nodes of
// CacheNodes in order.
func (t *Tree) Key(nodes []Node) (Key, error) {
	first, count := t.CacheNodes()
	if len(nodes) != count {
		return Key{}, fmt.Errorf("%d nodes of level %d, the key over the leaves %s has %d",
			len(nodes), CacheLevel, t.leaves, count)
	}

	cache := make([]byte, 0, CacheSize(t.leaves))
	cache = binary.LittleEndian.AppendUint32(cache, t.leaves.First)
	cache = binary.LittleEndian.AppendUint32(cache, t.leaves.Last)

	for i := range nodes {
		cache = append(cache, nodes[i][:]...)
	}

	level, base := nodes, first

	for z := CacheLevel + 1; z <= TreeHeight; z++ {
		child := func(index uint32) Node {
			if index < base || index-base >= uint32(len(level)) {
				return t.surrogate(z-1, index)
			}

			return level[index-base]
		}

		lo := uint32(uint64(t.leaves.First) >> z)
		hi := uint32(uint64(t.leaves.Last) >> z)
		parents := make([]Node, hi-lo+1)

		for j := lo; ; j++ {
			parents[j-lo] = t.parent(z, j, child(2*j), child(2*j+1))

			if j == hi {
				break
			}
		}

		level, base = parents, lo
	}

	key := Key{Cache: cache}

	copy(key.PublicKey[:], t.param[:])
	copy(key.PublicKey[NodeSize:], level[0][:])

	return key, nil
}

// ComputeKey hashes the key of seed over leaves on all CPU cores. It returns ctx.Err()
// when ctx is cancelled.
func ComputeKey(ctx context.Context, seed [32]byte, leaves pq.Range) (Key, error) {
	return BuildKey(ctx, NewCPUBuilder(), seed, leaves)
}

// hashNodes hashes the nodes of CacheLevel from the index first on into nodes, on all
// CPU cores. Cancellation is checked once per node.
func hashNodes(ctx context.Context, t *Tree, first uint32, nodes []Node) error {
	var next atomic.Uint64

	g, gctx := errgroup.WithContext(ctx)

	for range min(runtime.GOMAXPROCS(0), len(nodes)) {
		g.Go(func() error {
			for {
				i := next.Add(1) - 1
				if i >= uint64(len(nodes)) {
					return nil
				}

				if err := gctx.Err(); err != nil {
					return err
				}

				nodes[i] = t.node(CacheLevel, first+uint32(i))
			}
		})
	}

	return g.Wait()
}

// KeystoreCache converts a zero-based power-of-two leanVM cache to ERC-8519 level 13 and checks its
// root. It uses the native cache buffer as scratch space.
func (t *Tree) KeystoreCache(cache []byte, pubkey [PublicKeySize]byte) ([]byte, error) {
	const exportLevel = 13
	if _, ok := t.leaves.LogLifetime(); !ok || len(cache) != CacheSize(t.leaves) ||
		binary.LittleEndian.Uint32(cache[:4]) != 0 || binary.LittleEndian.Uint32(cache[4:8]) != t.leaves.Last {
		return nil, fmt.Errorf("leanXMSS cache range or length differs from the keystore")
	}
	if t.param != (Node)(pubkey[:NodeSize]) {
		return nil, fmt.Errorf("leanXMSS public parameter does not match the seed")
	}
	nodes := cache[cacheHeaderSize:]
	var out []byte
	for level := CacheLevel + 1; level <= TreeHeight; level++ {
		if len(nodes) == NodeSize {
			// Above the lifetime only the left child intersects the active leaves.
			parent := t.parent(level, 0, Node(nodes), t.surrogate(level-1, 1))
			copy(nodes, parent[:])
		} else {
			count := len(nodes) / (2 * NodeSize)
			for i := range count {
				pair := nodes[2*i*NodeSize:]
				parent := t.parent(level, uint32(i), Node(pair[:NodeSize]), Node(pair[NodeSize:2*NodeSize]))
				copy(nodes[i*NodeSize:], parent[:])
			}
			nodes = nodes[:count*NodeSize]
		}
		if level == exportLevel {
			out = make([]byte, 0, 2+cacheHeaderSize+len(nodes))
			out = append(out, 1, exportLevel)
			out = append(out, cache[:cacheHeaderSize]...)
			out = append(out, nodes...)
		}
	}
	if Node(nodes) != Node(pubkey[NodeSize:]) {
		return nil, fmt.Errorf("leanXMSS cache root does not match the public key")
	}
	return out, nil
}
