// Package xmss derives leanXMSS public keys and tree caches from ERC-8517 xmss seeds, and
// signs with the keys.
//
// A key is built over a range of leaf indices. The key of the full range, all 2^32
// leaves, has the default ERC-8519 lifetime and takes hours to build. A key pruned to a
// smaller range is built in a time proportional to the range, signs at the leaves of the
// range only, and has another public key than the full key and than the key of any other
// range.
//
// The work is done by leanVM, which needs cgo. A build without cgo still compiles: it has
// Supported == false and every function returns ErrUnsupported.
package xmss

import (
	"errors"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

const (
	// PublicKeySize is the length in bytes of a leanXMSS public key: its public parameter
	// and the root of its tree (P || root), 20 bytes each.
	PublicKeySize = 40
	// MessageSize is the length in bytes of the message a leanXMSS key signs.
	MessageSize = 40
	// SignatureSize is the length in bytes of a leanXMSS signature.
	SignatureSize = 2264

	// cacheLevel is the level of the tree a tree cache holds: a node of it has 2^10
	// leaves below it.
	cacheLevel = 10
	// cacheNodeSize is the length in bytes of a node of the tree.
	cacheNodeSize = 20
	// cacheHeaderSize is the length of the range a tree cache starts with: the first
	// and the last leaf, 4 little-endian bytes each.
	cacheHeaderSize = 8
)

// ErrUnsupported is returned by every function of a build without cgo.
var ErrUnsupported = errors.New("this build has no leanXMSS support: rebuild with cgo")

// CacheSize is the length in bytes of the tree cache of a key over leaves, as
// PublicKeyAndCache returns it: the range, then the nodes of level 10 of the tree that
// have a leaf of the range below them. The cache of the full key is 80 MiB.
func CacheSize(leaves pq.Range) int {
	nodes := int(leaves.Last>>cacheLevel-leaves.First>>cacheLevel) + 1

	return cacheHeaderSize + cacheNodeSize*nodes
}
