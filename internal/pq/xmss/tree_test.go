package xmss

import (
	"context"
	"encoding/hex"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// The xmss seed of account m/5326/3600/1/0/0 of the ERC-8517 seed vectors and its
// leanXMSS public key over the leaves 0 to 15, as leanVM 0.25.0 builds it: a
// build without cgo checks the tree against leanVM with it.
const (
	vectorSeed   = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	vectorPubkey = "2800e8e0ff40c6fe75454b44d343a50f126e1d06a7bf79c61f70c4fa58f1ada34499a949a72a7b58"
)

func vectorTree(t *testing.T, leaves pq.Range) *Tree {
	t.Helper()

	raw, err := hex.DecodeString(vectorSeed)
	require.NoError(t, err)

	tree, err := NewTree([32]byte(raw), leaves)
	require.NoError(t, err)

	return tree
}

func TestComputeKeyVector(t *testing.T) {
	leaves := pq.Range{First: 0, Last: 15}
	tree := vectorTree(t, leaves)

	key, err := ComputeKey(t.Context(), tree.seed, leaves)
	require.NoError(t, err)
	assert.Equal(t, vectorPubkey, hex.EncodeToString(key.PublicKey[:]))
	assert.Equal(t, tree.param[:], key.PublicKey[:NodeSize], "the public parameter")
	require.Len(t, key.Cache, CacheSize(leaves))
	assert.Equal(t, []byte{0, 0, 0, 0, 15, 0, 0, 0}, key.Cache[:8])

	// The one node of the cache: the root of the first 1024 leaves, of which those
	// from 16 on are surrogates.
	node, err := tree.Node(CacheLevel, 0)
	require.NoError(t, err)
	assert.Equal(t, node[:], key.Cache[8:])

	_, err = ComputeKey(t.Context(), tree.seed, pq.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, err = ComputeKey(ctx, tree.seed, leaves)
	require.ErrorIs(t, err, context.Canceled)
}

func TestNodes(t *testing.T) {
	tests := []struct {
		leaves     pq.Range
		cacheFirst uint32
		cacheCount int
		wholeFirst uint32
		wholeCount int
	}{
		{pq.Range{First: 0, Last: 0}, 0, 1, 1, 0},
		{pq.Range{First: 0, Last: 15}, 0, 1, 1, 0},
		{pq.Range{First: 0, Last: 1022}, 0, 1, 1, 0},
		{pq.Range{First: 0, Last: 1023}, 0, 1, 0, 1},
		{pq.Range{First: 1, Last: 1023}, 0, 1, 1, 0},
		{pq.Range{First: 0, Last: 1024}, 0, 2, 0, 1},
		{pq.Range{First: 1023, Last: 1024}, 0, 2, 1, 0},
		{pq.Range{First: 1024, Last: 4095}, 1, 3, 1, 3},
		{pq.Range{First: 100, Last: 5000}, 0, 5, 1, 3},
		{pq.Range{First: 0, Last: 65535}, 0, 64, 0, 64},
		{pq.Range{First: math.MaxUint32 - 4095, Last: math.MaxUint32}, 1<<22 - 4, 4, 1<<22 - 4, 4},
		{pq.Range{First: math.MaxUint32 - 4096, Last: math.MaxUint32}, 1<<22 - 5, 5, 1<<22 - 4, 4},
		{pq.Range{First: math.MaxUint32, Last: math.MaxUint32}, 1<<22 - 1, 1, 1 << 22, 0},
		{pq.FullRange, 0, 1 << 22, 0, 1 << 22},
	}

	for _, test := range tests {
		first, count := CacheNodes(test.leaves)
		assert.Equal(t, test.cacheFirst, first, "first node of the cache over %s", test.leaves)
		assert.Equal(t, test.cacheCount, count, "nodes of the cache over %s", test.leaves)
		assert.Equal(t, 8+20*count, CacheSize(test.leaves))

		first, count = WholeNodes(test.leaves)
		assert.Equal(t, test.wholeCount, count, "whole nodes over %s", test.leaves)

		if count > 0 {
			assert.Equal(t, test.wholeFirst, first, "first whole node over %s", test.leaves)
		}

		if _, ok := test.leaves.LogLifetime(); !ok {
			_, err := NewTree([32]byte{}, test.leaves)
			require.ErrorContains(t, err, "must cover 0 through 2^b-1")
			continue
		}
		tree := vectorTree(t, test.leaves)
		treeFirst, treeCount := tree.CacheNodes()
		assert.Equal(t, test.cacheFirst, treeFirst)
		assert.Equal(t, test.cacheCount, treeCount)
		assert.Equal(t, test.leaves, tree.Leaves())
	}
}

func TestTreeNode(t *testing.T) {
	leaves := pq.Range{Last: 0}
	tree := vectorTree(t, leaves)

	t.Run("a node is the hash of its children, a leaf or a surrogate", func(t *testing.T) {
		// Leaf zero is in the key, and its sibling is a surrogate.
		left, err := tree.Node(0, 0)
		require.NoError(t, err)
		assert.Equal(t, tree.Leaf(0), left)

		right, err := tree.Node(0, 1)
		require.NoError(t, err)
		assert.Equal(t, tree.surrogate(0, 1), right)
		assert.NotEqual(t, tree.Leaf(1), right)

		parent, err := tree.Node(1, 0)
		require.NoError(t, err)
		assert.Equal(t, tree.parent(1, 0, left, right), parent)

		// Nothing of the range is below node 1 of level 5: leaves 32 to 63.
		outside, err := tree.Node(5, 1)
		require.NoError(t, err)
		assert.Equal(t, tree.surrogate(5, 1), outside)
	})

	t.Run("out of range", func(t *testing.T) {
		for _, test := range []struct {
			level int
			index uint32
		}{{-1, 0}, {CacheLevel + 1, 0}, {CacheLevel, 1 << 22}, {1, 1 << 31}} {
			_, err := tree.Node(test.level, test.index)
			require.ErrorContains(t, err, "of the lower tree of a leanXMSS key")
		}
	})

	t.Run("keys over other ranges share no node", func(t *testing.T) {
		other := vectorTree(t, pq.Range{Last: 1})
		assert.NotEqual(t, tree.param, other.param)
		assert.NotEqual(t, tree.Leaf(0), other.Leaf(0))
	})
}

func TestKernelKey(t *testing.T) {
	tree := vectorTree(t, pq.Range{First: 0, Last: 4095})
	key := tree.KernelKey()

	// The public parameter in 3 lanes, of which the last holds 4 bytes, then the seed.
	assert.Zero(t, key[2]>>32)

	// The tree of the kernel hashes the nodes of the key that have all their leaves
	// in the range, and does not know the range.
	kernel := TreeFromKernelKey(key)
	assert.Equal(t, tree.param, kernel.param)
	assert.Equal(t, tree.seed, kernel.seed)
	assert.Equal(t, pq.FullRange, kernel.Leaves())

	for _, index := range []uint32{0, 3} {
		want, err := tree.Node(CacheLevel, index)
		require.NoError(t, err)

		got, err := kernel.Node(CacheLevel, index)
		require.NoError(t, err)
		assert.Equal(t, want, got)
	}
}

func TestTreeKeyRejects(t *testing.T) {
	tree := vectorTree(t, pq.Range{First: 0, Last: 2047})

	_, err := tree.Key(make([]Node, 1))
	require.EqualError(t, err, "1 nodes of level 10, the key over the leaves 0:2047 has 2")

	_, err = tree.Key(make([]Node, 3))
	require.EqualError(t, err, "3 nodes of level 10, the key over the leaves 0:2047 has 2")
}

// BenchmarkCacheNode hashes one node of the cache, 1024 one-time keys, on one goroutine.
// It must not allocate per hash.
func BenchmarkCacheNode(b *testing.B) {
	tree, err := NewTree([32]byte{1}, pq.FullRange)
	if err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()

	for i := range b.N {
		if _, err := tree.Node(CacheLevel, uint32(i)); err != nil {
			b.Fatal(err)
		}
	}
}
