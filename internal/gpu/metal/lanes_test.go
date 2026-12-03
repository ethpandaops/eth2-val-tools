package metal

import (
	"encoding/binary"
	"encoding/hex"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

const lanesTestSeed = "daf88216f203768b2b7f5ad1f660622ceed2a74e2d39c80adba2319fb494b341"

func lanesSeed(t *testing.T) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(lanesTestSeed)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return [32]byte(raw)
}

// lanesRandom is a fixed stream of random values: the tests are reproducible.
func lanesRandom() *rand.Rand {
	return rand.New(rand.NewPCG(0x8517, 0x5eed))
}

// shaderSqueeze is squeeze() of vrf.metal: the even bits of x, packed into 16 bits.
func shaderSqueeze(x uint32) uint32 {
	x &= 0x55555555
	x = (x | (x >> 1)) & 0x33333333
	x = (x | (x >> 2)) & 0x0F0F0F0F
	x = (x | (x >> 4)) & 0x00FF00FF
	x = (x | (x >> 8)) & 0x0000FFFF

	return x
}

// shaderInterleave is il() of vrf.metal, the shader's own split of a 64-bit value
// into its even and odd bits.
func shaderInterleave(v uint64) (even, odd uint32) {
	lo, hi := uint32(v), uint32(v>>32)
	even = shaderSqueeze(lo) | shaderSqueeze(hi)<<16
	odd = shaderSqueeze(lo>>1) | shaderSqueeze(hi>>1)<<16

	return even, odd
}

// shaderNode is a node as the shader writes it into its output buffer: the 4
// little-endian lanes of the digest, each as its even and its odd word.
func shaderNode(node [32]byte) []uint32 {
	words := make([]uint32, 0, nodeLanes)

	for lane := range 4 {
		even, odd := shaderInterleave(binary.LittleEndian.Uint64(node[8*lane:]))
		words = append(words, even, odd)
	}

	return words
}

func TestInterleaveFixed(t *testing.T) {
	tests := []struct {
		name string
		v    uint64
		even uint32
		odd  uint32
	}{
		{name: "zero", v: 0, even: 0, odd: 0},
		{name: "all ones", v: 0xFFFFFFFFFFFFFFFF, even: 0xFFFFFFFF, odd: 0xFFFFFFFF},
		{name: "even bits", v: 0x5555555555555555, even: 0xFFFFFFFF, odd: 0},
		{name: "odd bits", v: 0xAAAAAAAAAAAAAAAA, even: 0, odd: 0xFFFFFFFF},
		{name: "bit 0", v: 1, even: 1, odd: 0},
		{name: "bit 1", v: 2, even: 0, odd: 1},
		{name: "bit 62", v: 1 << 62, even: 1 << 31, odd: 0},
		{name: "bit 63", v: 1 << 63, even: 0, odd: 1 << 31},
		{name: "low word", v: 0x00000000FFFFFFFF, even: 0x0000FFFF, odd: 0x0000FFFF},
		{name: "high word", v: 0xFFFFFFFF00000000, even: 0xFFFF0000, odd: 0xFFFF0000},
		// 0x0123456789ABCDEF, nibble by nibble from the low end: F E D C B A 9 8 7 6
		// 5 4 3 2 1 0. A nibble b3 b2 b1 b0 gives the even bits b2 b0 and the odd bits
		// b3 b1: even 3 2 3 2 1 0 1 0 3 2 3 2 1 0 1 0, odd 3 3 2 2 3 3 2 2 1 1 0 0 1 1
		// 0 0 (two bits each, low end first).
		{name: "counting nibbles", v: 0x0123456789ABCDEF, even: 0x11BB11BB, odd: 0x0505AFAF},
		// The round constants of vrf.metal are split the same way: round 1 is
		// 0x0000000000008082 (RCE[1] = 0, RCO[1] = 0x89), round 2 is
		// 0x800000000000808a (RCE[2] = 0, RCO[2] = 0x8000008b).
		{name: "keccak round constant 1", v: 0x0000000000008082, even: 0, odd: 0x00000089},
		{name: "keccak round constant 2", v: 0x800000000000808A, even: 0, odd: 0x8000008B},
		// The padding bit of a keccak block, bit 63 of lane 16: o[16] = 0x80000000.
		{name: "keccak padding", v: 0x8000000000000000, even: 0, odd: 0x80000000},
		// "VRF_LEAF" as a little-endian lane: e[0] and o[0] of the shader's leaf().
		{
			name: "leaf domain", v: binary.LittleEndian.Uint64([]byte("VRF_LEAF")),
			even: 0xA9BAFACE, odd: 0x10023111,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			even, odd := interleave(test.v)
			require.Equal(t, test.even, even, "even")
			require.Equal(t, test.odd, odd, "odd")
			require.Equal(t, test.v, deinterleave(test.even, test.odd))

			shaderEven, shaderOdd := shaderInterleave(test.v)
			require.Equal(t, test.even, shaderEven, "shader even")
			require.Equal(t, test.odd, shaderOdd, "shader odd")
		})
	}
}

func TestInterleaveRoundTrip(t *testing.T) {
	random := lanesRandom()

	for range 10000 {
		v := random.Uint64()

		even, odd := interleave(v)
		require.Equal(t, v, deinterleave(even, odd))

		// The shader splits the leaf index the same way.
		shaderEven, shaderOdd := shaderInterleave(v)
		require.Equal(t, shaderEven, even)
		require.Equal(t, shaderOdd, odd)

		// And the other way round: every pair of words is a lane.
		even, odd = random.Uint32(), random.Uint32()
		gotEven, gotOdd := interleave(deinterleave(even, odd))
		require.Equal(t, even, gotEven)
		require.Equal(t, odd, gotOdd)
	}
}

func TestPrefixToLanes(t *testing.T) {
	// Lane i has the bits 2i (even) and 2i+1+32 (odd, upper half) set.
	var (
		prefix [7]uint64
		want   [prefixLanes]uint32
	)

	for i := range prefix {
		prefix[i] = 1<<(2*i) | 1<<(2*(i+16)+1)
		want[2*i] = 1 << i
		want[2*i+1] = 1 << (i + 16)
	}

	require.Equal(t, want, prefixToLanes(prefix))

	random := lanesRandom()

	for range 1000 {
		for i := range prefix {
			prefix[i] = random.Uint64()
		}

		lanes := prefixToLanes(prefix)

		for i, lane := range prefix {
			even, odd := interleave(lane)
			require.Equal(t, even, lanes[2*i])
			require.Equal(t, odd, lanes[2*i+1])
			require.Equal(t, lane, deinterleave(lanes[2*i], lanes[2*i+1]))
		}
	}
}

// The input the shader gets for a seed is the block vrf.KernelPrefix builds, and what
// the shader's leaf() does with it gives the block of every other leaf: it loads
// e[k] = sl[2k], o[k] = sl[2k+1], XORs il(index << 16) into lane 5 and
// il(index >> 48) into lane 6, and sets the last padding bit of the 136-byte block.
func TestPrefixToLanesKernelContract(t *testing.T) {
	seed := lanesSeed(t)
	lanes := prefixToLanes(vrf.KernelPrefix(seed))

	var block [7]uint64
	for k := range block {
		block[k] = deinterleave(lanes[2*k], lanes[2*k+1])
	}

	require.Equal(t, vrf.KernelPrefix(seed), block)

	indexes := []uint64{0, 1, 2, 0xFFFF, 0x10000, 1<<31 - 1, 1 << 47, 1 << 48,
		0x0123456789ABCDEF, 0xFFFFFFFFFFFFFFFF}

	for _, index := range indexes {
		even := make([]uint32, 7)
		odd := make([]uint32, 7)

		for k := range 7 {
			even[k], odd[k] = lanes[2*k], lanes[2*k+1]
		}

		indexEven, indexOdd := shaderInterleave(index << 16)
		even[5] ^= indexEven
		odd[5] ^= indexOdd

		indexEven, indexOdd = shaderInterleave(index >> 48)
		even[6] ^= indexEven
		odd[6] ^= indexOdd

		// The absorbed block: "VRF_SECRET" | seed | le64(index) | 0x01 | zeros.
		var absorbed [56]byte
		for k := range 7 {
			binary.LittleEndian.PutUint64(absorbed[8*k:], deinterleave(even[k], odd[k]))
		}

		message := absorbed[:len("VRF_SECRET")+32+8]
		require.Equal(t, "VRF_SECRET", string(message[:10]))
		require.Equal(t, seed[:], message[10:42])
		require.Equal(t, index, binary.LittleEndian.Uint64(message[42:]))
		require.Equal(t, []byte{0x01, 0, 0, 0, 0, 0}, absorbed[len(message):])

		hasher := sha3.NewLegacyKeccak256()
		_, err := hasher.Write(message)
		require.NoError(t, err)

		require.Equal(t, vrf.Secret(seed, index), [32]byte(hasher.Sum(nil)), "index %d", index)
	}
}

func TestNodeFromLanes(t *testing.T) {
	seed := lanesSeed(t)

	nodes := make([][32]byte, 0, 16)
	nodes = append(nodes, [32]byte{}, seed, vrf.Secret(seed, 7),
		vrf.Leaf(vrf.Secret(seed, 7), 7))

	for height := range 6 {
		node, err := vrf.Node(t.Context(), seed, height, 1)
		require.NoError(t, err)

		nodes = append(nodes, node)
	}

	random := lanesRandom()

	for range 6 {
		var node [32]byte
		for i := range node {
			node[i] = byte(random.Uint32())
		}

		nodes = append(nodes, node)
	}

	for _, node := range nodes {
		// The words of the node as the shader emits them.
		words := shaderNode(node)
		require.Len(t, words, nodeLanes)
		require.Equal(t, node, nodeFromLanes(words))

		// Words after the node are not part of it.
		require.Equal(t, node, nodeFromLanes(append(words, 0xFFFFFFFF, 0xFFFFFFFF)))

		// The inverse, written out: every lane of the node is one pair of words.
		for lane := range 4 {
			require.Equal(t, binary.LittleEndian.Uint64(node[8*lane:]),
				deinterleave(words[2*lane], words[2*lane+1]))
		}
	}

	// Byte 0 of the node is in the low bits of the first pair of words.
	first := nodeFromLanes([]uint32{0b0001, 0b0010, 0, 0, 0, 0, 0, 1 << 31})
	want := [32]byte{}
	want[0] = 0b00001001
	want[31] = 0x80
	require.Equal(t, want, first)
}

// The launcher returns the root of the first subtree, node 1 of every level above the
// subtrees and the root of the tree, each as the shader stores it. Built here from
// the nodes of the reference worker, the conversion must give the reference result.
func TestResultFromLanes(t *testing.T) {
	seed := lanesSeed(t)

	tests := []struct {
		name          string
		depth         int
		subtreeHeight int
	}{
		{name: "no level above the subtree", depth: 4, subtreeHeight: 4},
		{name: "one level", depth: 5, subtreeHeight: 4},
		{name: "several levels", depth: 9, subtreeHeight: 4},
		{name: "subtrees of height 1", depth: 6, subtreeHeight: 1},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			reference := gputest.NewReferenceWorker(
				gpu.Info{Backend: gpu.BackendMetal}, test.subtreeHeight)

			want, err := reference.HashTree(t.Context(),
				gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Depth: test.depth})
			require.NoError(t, err)

			top := test.depth - test.subtreeHeight
			require.Len(t, want.Siblings, top)

			words := make([]uint32, 0, nodeLanes*(top+2))
			words = append(words, shaderNode(want.FirstSubtree)...)

			for _, sibling := range want.Siblings {
				words = append(words, shaderNode(sibling)...)
			}

			words = append(words, shaderNode(want.Root)...)

			got, err := resultFromLanes(words, top)
			require.NoError(t, err)
			require.Equal(t, want, got)

			// The result is what the device hasher accepts: the first subtree is the
			// CPU's, and the root follows from it and the siblings.
			state, err := vrf.ComputeState(t.Context(), seed, test.depth)
			require.NoError(t, err)
			require.Equal(t, state.Root, got.Root)
			require.Equal(t, state.Siblings[test.subtreeHeight:], append([][32]byte{}, got.Siblings...))
		})
	}
}

func TestResultFromLanesLength(t *testing.T) {
	tests := []struct {
		name  string
		words int
		top   int
		want  string
	}{
		{name: "too short", words: 16, top: 1, want: "metal returned 16 words for 1 levels, want 24"},
		{name: "too long", words: 32, top: 1, want: "metal returned 32 words for 1 levels, want 24"},
		{name: "empty", words: 0, top: 0, want: "metal returned 0 words for 0 levels, want 16"},
		{name: "negative levels", words: 8, top: -1, want: "metal returned 8 words for -1 levels, want 8"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result, err := resultFromLanes(make([]uint32, test.words), test.top)
			require.EqualError(t, err, test.want)
			require.Nil(t, result)
		})
	}
}
