package vrf_test

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/crypto/sha3"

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

func keccak256(parts ...[]byte) [32]byte {
	h := sha3.NewLegacyKeccak256()
	for _, part := range parts {
		h.Write(part)
	}

	return [32]byte(h.Sum(nil))
}

func le64(v uint64) []byte {
	return binary.LittleEndian.AppendUint64(nil, v)
}

func TestHashes(t *testing.T) {
	seed := bytes32(t, seedA)

	tests := []struct {
		name  string
		index uint64
	}{
		{"first leaf", 0},
		{"second leaf", 1},
		{"last leaf", 1<<31 - 1},
		{"all index bytes", 0x0123456789abcdef},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			secret := vrf.Secret(seed, tt.index)
			assert.Equal(t, keccak256([]byte("VRF_SECRET"), seed[:], le64(tt.index)), secret)

			leaf := vrf.Leaf(secret, tt.index)
			assert.Equal(t, keccak256([]byte("VRF_LEAF"), secret[:], le64(tt.index)), leaf)

			node, err := vrf.Node(t.Context(), seed, 0, tt.index)
			require.NoError(t, err)
			assert.Equal(t, leaf, node)
		})
	}

	left, right := vrf.Secret(seed, 1), vrf.Secret(seed, 2)
	assert.Equal(t, keccak256(left[:], right[:]), vrf.HashPair(left, right))
	assert.NotEqual(t, vrf.HashPair(left, right), vrf.HashPair(right, left))
}

func TestNode(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedA)

	t.Run("pinned vector", func(t *testing.T) {
		got, err := vrf.Node(ctx, seed, 18, 1)
		require.NoError(t, err)
		assert.Equal(t, "7bfa822fd12d715cc63754b628b6c9f8009f02269aa8802a9706968ef67bd679",
			hex.EncodeToString(got[:]))
	})

	t.Run("a node is the hash of its children", func(t *testing.T) {
		for _, height := range []int{1, 5, 11} {
			left, err := vrf.Node(ctx, seed, height-1, 6)
			require.NoError(t, err)

			right, err := vrf.Node(ctx, seed, height-1, 7)
			require.NoError(t, err)

			parent, err := vrf.Node(ctx, seed, height, 3)
			require.NoError(t, err)
			assert.Equal(t, vrf.HashPair(left, right), parent, "height %d", height)
		}
	})

	t.Run("cancelled", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(ctx)
		cancel()

		for _, height := range []int{0, 3, 16, 18} {
			_, err := vrf.Node(cancelled, seed, height, 0)
			require.ErrorIs(t, err, context.Canceled, "height %d", height)
		}
	})

	t.Run("out of range", func(t *testing.T) {
		tests := []struct {
			name   string
			height int
			index  uint64
		}{
			{"negative height", -1, 0},
			{"height above the index space", 64, 0},
			{"index above the index space", 40, 1 << 24},
		}

		for _, tt := range tests {
			_, err := vrf.Node(ctx, seed, tt.height, tt.index)
			require.ErrorContains(t, err, "of a VRF tree", tt.name)
		}

		_, err := vrf.Node(ctx, seed, 0, 1<<64-1)
		require.NoError(t, err)
	})
}

func TestComputeState(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedB)

	const depth = 12

	state, err := vrf.ComputeState(ctx, seed, depth)
	require.NoError(t, err)

	root, err := vrf.Node(ctx, seed, depth, 0)
	require.NoError(t, err)
	assert.Equal(t, root, state.Root, "the root of the state is not the root of the tree")

	require.Len(t, state.Siblings, depth)
	assert.Equal(t, "1955c637993693316c9b8196059d3addc739eb3c8975a4df43f91de27364852f",
		hex.EncodeToString(state.Siblings[0][:]))

	for height, sibling := range state.Siblings {
		want, err := vrf.Node(ctx, seed, height, 1)
		require.NoError(t, err)
		assert.Equal(t, want, sibling, "sibling at height %d", height)
	}

	t.Run("record", func(t *testing.T) {
		record := state.Record()

		require.Len(t, record, 36+32*depth)
		assert.Equal(t, vrf.StateRecordSize(depth), len(record))
		assert.Equal(t, state.Root[:], record[:32])
		assert.Equal(t, make([]byte, 4), record[32:36])

		for i, sibling := range state.Siblings {
			assert.Equal(t, sibling[:], record[36+32*i:68+32*i], "sibling %d", i)
		}
	})

	t.Run("sizes", func(t *testing.T) {
		assert.Equal(t, 31, vrf.TreeDepth)
		assert.Equal(t, 1028, vrf.StateSize)
		assert.Equal(t, vrf.StateSize, vrf.StateRecordSize(vrf.TreeDepth))
		assert.Equal(t, 36, vrf.StateRecordSize(0))
	})

	t.Run("depth 0", func(t *testing.T) {
		leaf, err := vrf.ComputeState(ctx, seed, 0)
		require.NoError(t, err)
		assert.Equal(t, vrf.Leaf(vrf.Secret(seed, 0), 0), leaf.Root)
		assert.Empty(t, leaf.Siblings)
		assert.Len(t, leaf.Record(), 36)
	})

	t.Run("invalid depth", func(t *testing.T) {
		for _, depth := range []int{-1, vrf.TreeDepth + 1} {
			_, err := vrf.ComputeState(ctx, seed, depth)
			require.ErrorContains(t, err, "invalid VRF tree depth")
		}
	})

	t.Run("cancelled", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(ctx)
		cancel()

		_, err := vrf.ComputeState(cancelled, seed, depth)
		require.ErrorIs(t, err, context.Canceled)
	})
}

func TestKernelPrefix(t *testing.T) {
	seed := bytes32(t, seedB)
	prefix := vrf.KernelPrefix(seed)

	// block is the 56 bytes the lanes stand for, with the leaf index XORed in as the
	// kernel does it.
	block := func(index uint64) []byte {
		lanes := prefix
		lanes[5] ^= index << 16
		lanes[6] ^= index >> 48

		out := make([]byte, 0, 56)
		for _, lane := range lanes {
			out = binary.LittleEndian.AppendUint64(out, lane)
		}

		return out
	}

	t.Run("layout", func(t *testing.T) {
		b := block(0)

		assert.Equal(t, "VRF_SECRET", string(b[:10]))
		assert.Equal(t, seed[:], b[10:42])
		assert.Equal(t, make([]byte, 8), b[42:50], "leaf index 0")
		assert.Equal(t, byte(0x01), b[50], "keccak padding")
		assert.Equal(t, make([]byte, 5), b[51:])
	})

	// Absorbing the block is hashing its first 50 bytes: the sponge appends the 0x01
	// the block carries at byte 50 itself (and 0x80 at the end of the rate, which the
	// kernel sets in lane 16).
	for _, index := range []uint64{0, 1, 1<<31 - 1, 0x0123456789abcdef} {
		b := block(index)

		require.Equal(t, byte(0x01), b[50], "index %#x reached the padding", index)
		assert.Equal(t, vrf.Secret(seed, index), keccak256(b[:50]), "index %#x", index)
	}
}
