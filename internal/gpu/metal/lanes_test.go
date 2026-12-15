package metal

import (
	"encoding/binary"
	"encoding/hex"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/require"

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

// shaderNode is a node as the shader writes it into its output buffer: the 5
// little-endian lanes of the node, each as its even and its odd word.
func shaderNode(node gpu.Node) []uint32 {
	var buffer [gpu.NodeBufferSize]byte

	copy(buffer[:], node[:])

	words := make([]uint32, 0, nodeLanes)

	for lane := range gpu.NodeLanes {
		even, odd := shaderInterleave(binary.LittleEndian.Uint64(buffer[8*lane:]))
		words = append(words, even, odd)
	}

	return words
}

// shaderBlock is the state the shader absorbs before keccak_f: e and o of the 17 lanes
// of the rate, with the last padding bit of the block set as the shader sets it.
type shaderBlock struct {
	e, o [17]uint32
}

// bytes returns the 136 bytes of the block.
func (b *shaderBlock) bytes() []byte {
	out := make([]byte, 0, 136)

	for k := range b.e {
		out = binary.LittleEndian.AppendUint64(out, deinterleave(b.e[k], b.o[k]))
	}

	return out
}

// shakeBlock is the one block SHAKE256 absorbs for a message shorter than its rate.
func shakeBlock(message []byte) []byte {
	block := make([]byte, 136)

	copy(block, message)
	block[len(message)] ^= 0x1f
	block[135] ^= 0x80

	return block
}

// shaderLeafBlock is what leaf() of vrf.metal absorbs.
func shaderLeafBlock(se, so [5]uint32, index uint64) *shaderBlock {
	var b shaderBlock

	b.e[0], b.o[0] = 0xa9baface, 0x10023111

	for k := range 5 {
		b.e[1+k], b.o[1+k] = se[k], so[k]
	}

	b.e[6], b.o[6] = shaderInterleave(index)
	b.e[7], b.o[7] = 0x7, 0x3
	b.o[16] = 0x80000000

	return &b
}

// shaderPairBlock is what pair() of vrf.metal absorbs.
func shaderPairBlock(l, r []uint32) *shaderBlock {
	var b shaderBlock

	for k := range 5 {
		b.e[k], b.o[k] = l[2*k], l[2*k+1]
		b.e[5+k], b.o[5+k] = r[2*k], r[2*k+1]
	}

	b.e[10], b.o[10] = 0x7, 0x3
	b.o[16] = 0x80000000

	return &b
}

// shaderSecretLanes reads the 5 lanes of a secret from lane pos of a squeezed block the
// way subtree() of vrf.metal does. The secret must not cross the end of the block.
func shaderSecretLanes(b *shaderBlock, pos uint32) (se, so [5]uint32) {
	for k := range 5 {
		se[k], so[k] = b.e[pos], b.o[pos]
		pos++
	}

	return se, so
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
// the shader's subtree() does with it gives the block of every other secret batch: it
// loads e[k] = sl[2k], o[k] = sl[2k+1], XORs il(batch << 16) into lane 5 and
// il(batch >> 48) into lane 6, and sets the last padding bit of the 136-byte block.
func TestPrefixToLanesKernelContract(t *testing.T) {
	seed := lanesSeed(t)
	lanes := prefixToLanes(vrf.KernelPrefix(seed))

	var block [7]uint64
	for k := range block {
		block[k] = deinterleave(lanes[2*k], lanes[2*k+1])
	}

	require.Equal(t, vrf.KernelPrefix(seed), block)

	batches := []uint64{0, 1, 2, 0xFFFF, 0x10000, 1<<22 - 1, 1 << 47, 1 << 48,
		0x0123456789ABCDEF, 0xFFFFFFFFFFFFFFFF}

	for _, batch := range batches {
		var b shaderBlock

		for k := range 7 {
			b.e[k], b.o[k] = lanes[2*k], lanes[2*k+1]
		}

		batchEven, batchOdd := shaderInterleave(batch << 16)
		b.e[5] ^= batchEven
		b.o[5] ^= batchOdd

		batchEven, batchOdd = shaderInterleave(batch >> 48)
		b.e[6] ^= batchEven
		b.o[6] ^= batchOdd
		b.o[16] = 0x80000000

		// The absorbed block: "VRF_SECRET" | seed | le64(batch), padded.
		message := append([]byte("VRF_SECRET"), seed[:]...)
		message = binary.LittleEndian.AppendUint64(message, batch)

		require.Equal(t, shakeBlock(message), b.bytes(), "batch %d", batch)
	}
}

// The secrets of a batch are read from the squeezed stream lane by lane, each lane as
// its e and o words. leaf() packs the lanes of a secret, the index of the leaf and the
// padding into the block SHAKE256 absorbs for "VRF_LEAF" | secret | le64(index).
func TestShaderLeafBlock(t *testing.T) {
	random := lanesRandom()

	// A squeezed block: 17 lanes of the stream.
	var squeezed shaderBlock

	stream := make([]byte, 0, 136)

	for k := range squeezed.e {
		lane := random.Uint64()
		squeezed.e[k], squeezed.o[k] = shaderInterleave(lane)
		stream = binary.LittleEndian.AppendUint64(stream, lane)
	}

	indexes := []uint64{0, 1, 1023, 1024, 1<<32 - 1, 0x89ABCDEF, 0x0123456789ABCDEF}

	for pos := uint32(0); pos+5 <= 17; pos++ {
		se, so := shaderSecretLanes(&squeezed, pos)
		secret := stream[8*pos : 8*pos+40]

		for _, index := range indexes {
			message := append([]byte("VRF_LEAF"), secret...)
			message = binary.LittleEndian.AppendUint64(message, index)

			require.Equal(t, shakeBlock(message), shaderLeafBlock(se, so, index).bytes(),
				"position %d index %d", pos, index)
		}
	}
}

// pair() packs two nodes, 10 words each, into the block SHAKE256 absorbs for l | r.
func TestShaderPairBlock(t *testing.T) {
	seed := lanesSeed(t)
	secret := vrf.Secret(seed, 7)

	nodes := make([]gpu.Node, 0, 10)
	nodes = append(nodes, gpu.Node{}, secret, vrf.Leaf(secret, 7), vrf.Surrogate(seed, 3, 9))

	random := lanesRandom()

	for range 6 {
		var node gpu.Node
		for i := range node {
			node[i] = byte(random.Uint32())
		}

		nodes = append(nodes, node)
	}

	for _, left := range nodes {
		for _, right := range nodes {
			message := append(append([]byte{}, left[:]...), right[:]...)

			require.Equal(t, shakeBlock(message),
				shaderPairBlock(shaderNode(left), shaderNode(right)).bytes())
		}
	}
}

func TestNodeFromLanes(t *testing.T) {
	seed := lanesSeed(t)
	secret := vrf.Secret(seed, 7)

	nodes := make([]gpu.Node, 0, 16)
	nodes = append(nodes, gpu.Node{}, secret, vrf.Leaf(secret, 7), vrf.Surrogate(seed, 2, 5))

	for height := range 6 {
		node, err := vrf.Subtree(seed, height, 1)
		require.NoError(t, err)

		nodes = append(nodes, node)
	}

	random := lanesRandom()

	for range 6 {
		var node gpu.Node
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
	}

	// Byte 0 of the node is in the low bits of the first pair of words, byte 39 in the
	// high bits of the last pair.
	first := nodeFromLanes([]uint32{0b0001, 0b0010, 0, 0, 0, 0, 0, 0, 0, 1 << 31})
	want := gpu.Node{}
	want[0] = 0b00001001
	want[39] = 0x80
	require.Equal(t, want, first)
}

// The launcher returns the nodes of a job in order, each as the shader stores it. Built
// here from the nodes of the reference worker, the conversion must give the reference
// result.
func TestResultFromLanes(t *testing.T) {
	seed := lanesSeed(t)

	tests := []struct {
		name   string
		height int
		first  uint64
		count  int
	}{
		{name: "one subtree", height: 10, first: 3, count: 1},
		{name: "several subtrees", height: 10, first: 1<<22 - 5, count: 5},
		{name: "a layer above the subtrees", height: 12, first: 9, count: 3},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			reference := gputest.NewReferenceWorker(
				gpu.Info{Backend: gpu.BackendMetal}, gpu.MinSubtreeHeight)

			want, err := reference.HashTree(t.Context(), gpu.TreeJob{
				Prefix: vrf.KernelPrefix(seed),
				Height: test.height,
				First:  test.first,
				Count:  test.count,
			})
			require.NoError(t, err)

			words := make([]uint32, 0, nodeLanes*test.count)

			for _, node := range want.Nodes {
				words = append(words, shaderNode(node)...)
			}

			got, err := resultFromLanes(words, test.count)
			require.NoError(t, err)
			require.Equal(t, want, got)
		})
	}
}

func TestResultFromLanesLength(t *testing.T) {
	tests := []struct {
		name  string
		words int
		count int
		want  string
	}{
		{name: "too short", words: 10, count: 2, want: "metal returned 10 words for 2 nodes, want 20"},
		{name: "too long", words: 30, count: 2, want: "metal returned 30 words for 2 nodes, want 20"},
		{name: "no nodes", words: 0, count: 0, want: "metal returned 0 words for 0 nodes, want 0"},
		{name: "negative count", words: 10, count: -1, want: "metal returned 10 words for -1 nodes, want -10"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result, err := resultFromLanes(make([]uint32, test.words), test.count)
			require.EqualError(t, err, test.want)
			require.Nil(t, result)
		})
	}
}
