package vrf_test

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

const (
	seedA = "543fc5a4d86e79a434e9741770f7ee17c25bdc31be8d61436d7f9836538b03df"
	seedB = "daf88216f203768b2b7f5ad1f660622ceed2a74e2d39c80adba2319fb494b341"
)

func bytes32(t *testing.T, s string) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return [32]byte(raw)
}

// shake256 is SHAKE256 of the parts, read to size bytes.
func shake256(size int, parts ...[]byte) []byte {
	h := sha3.NewShake256()
	for _, part := range parts {
		_, _ = h.Write(part)
	}

	out := make([]byte, size)
	_, _ = h.Read(out)

	return out
}

func shake40(parts ...[]byte) vrf.Value {
	return vrf.Value(shake256(vrf.ValueSize, parts...))
}

func le64(v uint64) []byte {
	return binary.LittleEndian.AppendUint64(nil, v)
}

// nodeByTheRule is the node at height and index of the tree of seed pruned to slots,
// by the rule of the specification alone: a surrogate above no slot of the range, a
// leaf at height 0, and the hash of its children otherwise.
func nodeByTheRule(seed [32]byte, slots pq.Range, height int, index uint64) vrf.Value {
	if (index+1)<<height <= uint64(slots.First) || index<<height > uint64(slots.Last) {
		return shake40([]byte("VRF_SURROGATE"), seed[:], le64(index), []byte{byte(height)})
	}

	if height == 0 {
		return vrf.Leaf(vrf.Secret(seed, index), index)
	}

	return vrf.HashPair(
		nodeByTheRule(seed, slots, height-1, 2*index),
		nodeByTheRule(seed, slots, height-1, 2*index+1))
}

func TestHashes(t *testing.T) {
	seed := bytes32(t, seedA)

	slots := []uint64{0, 1, 1023, 1024, 1<<32 - 1, 0x89abcdef}

	for _, slot := range slots {
		// The secrets of a batch are one SHAKE256 stream, 40 bytes per slot.
		stream := shake256(1024*40, []byte("VRF_SECRET"), seed[:], le64(slot/1024))
		at := 40 * (slot % 1024)

		secret := vrf.Secret(seed, slot)
		assert.Equal(t, vrf.Value(stream[at:at+40]), secret, "secret %d", slot)

		leaf := vrf.Leaf(secret, slot)
		assert.Equal(t, shake40([]byte("VRF_LEAF"), secret[:], le64(slot)), leaf, "leaf %d", slot)

		node, err := vrf.Subtree(seed, 0, slot)
		require.NoError(t, err)
		assert.Equal(t, leaf, node, "node %d", slot)
	}

	left, right := vrf.Secret(seed, 1), vrf.Secret(seed, 2)
	assert.Equal(t, shake40(left[:], right[:]), vrf.HashPair(left, right))
	assert.NotEqual(t, vrf.HashPair(left, right), vrf.HashPair(right, left))

	assert.Equal(t,
		shake40([]byte("VRF_SURROGATE"), seed[:], le64(0x0123456789abcdef), []byte{31}),
		vrf.Surrogate(seed, 31, 0x0123456789abcdef))
}

func TestSubtree(t *testing.T) {
	seed := bytes32(t, seedA)

	t.Run("a node is the hash of its children", func(t *testing.T) {
		for _, height := range []int{1, 5, 10, 11, 13} {
			left, err := vrf.Subtree(seed, height-1, 6)
			require.NoError(t, err)

			right, err := vrf.Subtree(seed, height-1, 7)
			require.NoError(t, err)

			parent, err := vrf.Subtree(seed, height, 3)
			require.NoError(t, err)
			assert.Equal(t, vrf.HashPair(left, right), parent, "height %d", height)
		}
	})

	t.Run("the last node of a layer", func(t *testing.T) {
		got, err := vrf.Subtree(seed, 3, 1<<29-1)
		require.NoError(t, err)
		assert.Equal(t, nodeByTheRule(seed, pq.FullRange, 3, 1<<29-1), got)
	})

	t.Run("out of range", func(t *testing.T) {
		tests := []struct {
			name   string
			height int
			index  uint64
		}{
			{"negative height", -1, 0},
			{"height above the tree", 33, 0},
			{"index above the layer", 12, 1 << 20},
			{"second root", 32, 1},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				_, err := vrf.Subtree(seed, tt.height, tt.index)
				require.ErrorContains(t, err, "of a VRF tree")
			})
		}
	})
}

func TestLayerHeightAndCacheSize(t *testing.T) {
	tests := []struct {
		slots  pq.Range
		height int
		nodes  int
	}{
		{pq.Range{First: 0, Last: 0}, 0, 1},
		{pq.Range{First: 9, Last: 10}, 1, 2},
		{pq.Range{First: 0, Last: 2}, 1, 2},
		{pq.Range{First: 0, Last: 3}, 1, 2},
		{pq.Range{First: 0, Last: 4}, 2, 2},
		{pq.Range{First: 1000, Last: 1999}, 5, 32},
		{pq.Range{First: 0, Last: 65535}, 8, 256},
		{pq.Range{First: 0, Last: 65536}, 9, 129},
		{pq.Range{First: 0, Last: 1<<20 - 1}, 10, 1024},
		{pq.Range{First: 5, Last: 1<<20 + 4}, 10, 1025},
		{pq.Range{First: 1 << 31, Last: math.MaxUint32}, 16, 1 << 15},
		{pq.Range{First: 1, Last: math.MaxUint32}, 16, 1 << 16},
		{pq.FullRange, 16, 1 << 16},
	}

	for _, tt := range tests {
		assert.Equal(t, tt.height, vrf.LayerHeight(tt.slots), "height of %s", tt.slots)
		assert.Equal(t, 8+40*tt.nodes, vrf.CacheSize(tt.slots), "cache of %s", tt.slots)
	}
}

// TestComputeKeyVectors pins keys that leanVM 0.23.0-beta.3 builds for the seed
// 01 00 .. 00, so that a build without cgo checks the tree against leanVM too.
func TestComputeKeyVectors(t *testing.T) {
	seed := [32]byte{1}

	tests := []struct {
		slots pq.Range
		root  string
	}{
		{pq.Range{Last: 1<<16 - 1},
			"5cd7e3fd2bd19a602839b8c5f50dab8ca67c89469276d873e4fed3f14abbb08d09d62e4c3f9a5bf7"},
		{pq.Range{Last: 1<<20 - 1},
			"e2ccab16ee0eb9f65934addf8b38b063e6935729f771b86265845951b984187a5f07f5aadeddcbe9"},
		{pq.Range{Last: 1<<24 - 1},
			"e9efc9ff5bb1233e3146e2cf8f7fb392f1c7d05f111ad8818e7fb5330891594a89299a4122b98960"},
	}

	for _, tt := range tests {
		t.Run(tt.slots.String(), func(t *testing.T) {
			key, err := vrf.ComputeKey(t.Context(), seed, tt.slots)
			require.NoError(t, err)
			assert.Equal(t, tt.root, hex.EncodeToString(key.Root[:]))
			assert.Len(t, key.Cache, vrf.CacheSize(tt.slots))
		})
	}
}

// TestComputeKey compares the root and the cached layer of keys over small ranges with
// the rule of the specification, applied node by node.
func TestComputeKey(t *testing.T) {
	seed := bytes32(t, seedB)

	ranges := []pq.Range{
		{First: 0, Last: 0},
		{First: 7, Last: 7},
		{First: 5, Last: 6},
		{First: 0, Last: 2},
		{First: 1020, Last: 1030},
		{First: 1000, Last: 1999},
		{First: 0, Last: 2047},
		{First: 3000, Last: 3000 + 1<<12},
		{First: math.MaxUint32 - 300, Last: math.MaxUint32},
	}

	for _, slots := range ranges {
		t.Run(slots.String(), func(t *testing.T) {
			key, err := vrf.ComputeKey(t.Context(), seed, slots)
			require.NoError(t, err)
			assert.Equal(t, nodeByTheRule(seed, slots, vrf.TreeDepth, 0), key.Root)

			height := vrf.LayerHeight(slots)
			want := binary.LittleEndian.AppendUint32(nil, slots.First)
			want = binary.LittleEndian.AppendUint32(want, slots.Last)

			for j := uint64(slots.First) >> height; j <= uint64(slots.Last)>>height; j++ {
				node := nodeByTheRule(seed, slots, height, j)
				want = append(want, node[:]...)
			}

			assert.Equal(t, want, key.Cache)
		})
	}

	t.Run("keys over other ranges are other keys", func(t *testing.T) {
		a, err := vrf.ComputeKey(t.Context(), seed, pq.Range{First: 0, Last: 1023})
		require.NoError(t, err)

		b, err := vrf.ComputeKey(t.Context(), seed, pq.Range{First: 0, Last: 1022})
		require.NoError(t, err)
		assert.NotEqual(t, a.Root, b.Root)
	})

	t.Run("invalid range", func(t *testing.T) {
		_, err := vrf.ComputeKey(t.Context(), seed, pq.Range{First: 2, Last: 1})
		require.ErrorContains(t, err, "the last index is before the first")
	})

	t.Run("cancelled", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(t.Context())
		cancel()

		for _, last := range []uint32{0, 100, 1<<16 - 1, 1<<22 - 1} {
			_, err := vrf.ComputeKey(cancelled, seed, pq.Range{Last: last})
			require.ErrorIs(t, err, context.Canceled, "%d slots", uint64(last)+1)
		}
	})
}

func TestKernelPrefix(t *testing.T) {
	seed := bytes32(t, seedA)
	prefix := vrf.KernelPrefix(seed)

	var block [56]byte
	for i, lane := range prefix {
		binary.LittleEndian.PutUint64(block[8*i:], lane)
	}

	// The block SHAKE256 absorbs for secret batch 0: the input and the padding byte.
	assert.Equal(t, "VRF_SECRET", string(block[:10]))
	assert.Equal(t, seed[:], block[10:42])
	assert.Equal(t, make([]byte, 8), block[42:50])
	assert.Equal(t, []byte{0x1f, 0, 0, 0, 0, 0}, block[50:])

	assert.NotEqual(t, prefix, vrf.KernelPrefix(bytes32(t, seedB)))
}

// BenchmarkSubtree hashes a subtree of 2^14 slots on one goroutine, which is what
// every worker of the CPU hasher does. It must not allocate per digest: an allocation
// per digest made the CPU hasher 16% slower.
func BenchmarkSubtree(b *testing.B) {
	var seed [32]byte

	b.ReportAllocs()

	for i := range b.N {
		if _, err := vrf.Subtree(seed, 14, uint64(i)); err != nil {
			b.Fatal(err)
		}
	}
}
