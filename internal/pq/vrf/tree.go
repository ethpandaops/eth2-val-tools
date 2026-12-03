// Package vrf implements the keccak Merkle tree behind a validator's VRF key: the
// tree specification, a CPU hasher, and a hasher that runs on a GPU worker and
// verifies its result on the CPU.
//
// Leaf i of the tree of a VRF seed is
//
//	keccak256("VRF_LEAF" | keccak256("VRF_SECRET" | seed | le64(i)) | le64(i))
//
// and an inner node is the keccak256 of its two children. The state of a tree is its
// root and the siblings of leaf 0 on the way up.
package vrf

import (
	"context"
	"encoding/binary"
	"fmt"
	"hash"
	"sync"

	"golang.org/x/crypto/sha3"
)

const (
	// TreeDepth is the depth of a validator's VRF tree.
	TreeDepth = 31
	// StateSize is the size of the state record of a tree of TreeDepth.
	StateSize = 32 + 4 + TreeDepth*32

	secretDomain = "VRF_SECRET"
	leafDomain   = "VRF_LEAF"

	// parallelHeight is the height of the subtrees one goroutine hashes on its own.
	parallelHeight = 16
)

// Secret is the secret of the leaf with the given index:
// keccak256("VRF_SECRET" | seed | le64(index)).
func Secret(seed [32]byte, index uint64) [32]byte {
	return newKeccak().secret(&seed, index)
}

// Leaf is the leaf with the given index and secret:
// keccak256("VRF_LEAF" | secret | le64(index)).
func Leaf(secret [32]byte, index uint64) [32]byte {
	return newKeccak().leaf(&secret, index)
}

// HashPair is the parent of two nodes: keccak256(left | right).
func HashPair(left, right [32]byte) [32]byte {
	return newKeccak().pair(&left, &right)
}

// Node is the node at the given height and index; subtrees above height 16 are
// hashed on separate goroutines. Returns ctx.Err() when cancelled.
func Node(ctx context.Context, seed [32]byte, height int, index uint64) ([32]byte, error) {
	if height < 0 || height > 63 || index>>(64-height) != 0 {
		return [32]byte{}, fmt.Errorf("no node %d at height %d of a VRF tree", index, height)
	}

	if err := ctx.Err(); err != nil {
		return [32]byte{}, err
	}

	return node(ctx, &seed, height, index)
}

// node hashes subtrees above parallelHeight on separate goroutines. Cancellation is
// checked once per subtree of parallelHeight, not per hash.
func node(ctx context.Context, seed *[32]byte, height int, index uint64) ([32]byte, error) {
	if height < parallelHeight {
		return newKeccak().node(seed, height, index), nil
	}

	if height == parallelHeight {
		if err := ctx.Err(); err != nil {
			return [32]byte{}, err
		}

		return newKeccak().node(seed, height, index), nil
	}

	var (
		wg      sync.WaitGroup
		left    [32]byte
		leftErr error
	)

	wg.Go(func() {
		left, leftErr = node(ctx, seed, height-1, 2*index)
	})

	right, rightErr := node(ctx, seed, height-1, 2*index+1)

	wg.Wait()

	if leftErr != nil {
		return [32]byte{}, leftErr
	}

	if rightErr != nil {
		return [32]byte{}, rightErr
	}

	return HashPair(left, right), nil
}

// State is what is stored of a hashed tree.
type State struct {
	Root     [32]byte
	Siblings [][32]byte // siblings of leaf 0, bottom up
}

// ComputeState hashes the tree of the given depth on the CPU.
func ComputeState(ctx context.Context, seed [32]byte, depth int) (State, error) {
	if err := validateDepth(depth); err != nil {
		return State{}, err
	}

	root, err := Node(ctx, seed, 0, 0)
	if err != nil {
		return State{}, err
	}

	siblings := make([][32]byte, depth)

	for height := range depth {
		siblings[height], err = Node(ctx, seed, height, 1)
		if err != nil {
			return State{}, err
		}

		root = HashPair(root, siblings[height])
	}

	return State{Root: root, Siblings: siblings}, nil
}

// Record is the state as it is stored in a .vrf file: root | 4 zero bytes | siblings.
func (s State) Record() []byte {
	out := make([]byte, 0, StateRecordSize(len(s.Siblings)))
	out = append(out, s.Root[:]...)
	out = append(out, 0, 0, 0, 0)

	for i := range s.Siblings {
		out = append(out, s.Siblings[i][:]...)
	}

	return out
}

// StateRecordSize is the size of the state record of a tree of the given depth:
// 36 + 32*depth.
func StateRecordSize(depth int) int {
	return 32 + 4 + 32*depth
}

// KernelPrefix returns the first 7 little-endian lanes of the 56-byte block
// "VRF_SECRET" | seed | le64(0) | 0x01, the input of gpu.TreeJob.
func KernelPrefix(seed [32]byte) [7]uint64 {
	var block [56]byte

	n := copy(block[:], secretDomain)
	n += copy(block[n:], seed[:])
	block[n+8] = 0x01

	var prefix [7]uint64
	for i := range prefix {
		prefix[i] = binary.LittleEndian.Uint64(block[8*i:])
	}

	return prefix
}

func validateDepth(depth int) error {
	if depth < 0 || depth > TreeDepth {
		return fmt.Errorf("invalid VRF tree depth %d: must be between 0 and %d", depth, TreeDepth)
	}

	return nil
}

// squeezer is implemented by the legacy keccak state: it reads the digest without
// the copy of the state that Sum makes.
type squeezer interface {
	Read(out []byte) (int, error)
}

// keccak is a reusable keccak256 state: hashing a subtree with one of them makes no
// allocation per hash.
type keccak struct {
	state   hash.Hash
	squeeze squeezer // nil if the state cannot be read directly
	buf     [64]byte
}

func newKeccak() *keccak {
	k := &keccak{state: sha3.NewLegacyKeccak256()}
	k.squeeze, _ = k.state.(squeezer)

	return k
}

func (k *keccak) sum(data []byte) (out [32]byte) {
	k.state.Reset()
	// hash.Hash: Write never returns an error.
	_, _ = k.state.Write(data)

	if k.squeeze != nil {
		// The legacy keccak state never fails to squeeze.
		_, _ = k.squeeze.Read(out[:])

		return out
	}

	k.state.Sum(out[:0])

	return out
}

func (k *keccak) secret(seed *[32]byte, index uint64) [32]byte {
	n := copy(k.buf[:], secretDomain)
	n += copy(k.buf[n:], seed[:])
	binary.LittleEndian.PutUint64(k.buf[n:], index)

	return k.sum(k.buf[:n+8])
}

func (k *keccak) leaf(secret *[32]byte, index uint64) [32]byte {
	n := copy(k.buf[:], leafDomain)
	n += copy(k.buf[n:], secret[:])
	binary.LittleEndian.PutUint64(k.buf[n:], index)

	return k.sum(k.buf[:n+8])
}

func (k *keccak) pair(left, right *[32]byte) [32]byte {
	copy(k.buf[:32], left[:])
	copy(k.buf[32:], right[:])

	return k.sum(k.buf[:])
}

// node hashes the subtree below the node at the given height and index on the
// calling goroutine.
func (k *keccak) node(seed *[32]byte, height int, index uint64) [32]byte {
	if height == 0 {
		secret := k.secret(seed, index)

		return k.leaf(&secret, index)
	}

	left := k.node(seed, height-1, 2*index)
	right := k.node(seed, height-1, 2*index+1)

	return k.pair(&left, &right)
}
