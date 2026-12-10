// Package leanvrf derives the VRF key of an ERC-8517 vrf seed with leanVM: its root and
// the cache a validator client loads instead of hashing the tree.
//
// Like a leanXMSS key, a VRF key is built over a range of slots. The key of the full
// range is the one of the specification; a key pruned to a smaller range is built in a
// time proportional to the range, proves the slots of the range only, and has another
// root than the full key and than the key of any other range.
//
// A build without cgo still compiles: it has Supported == false and every function
// returns xmss.ErrUnsupported.
package leanvrf

// RootSize is the length in bytes of a VRF root.
const RootSize = 36
