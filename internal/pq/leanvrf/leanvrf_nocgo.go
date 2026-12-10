//go:build !cgo

package leanvrf

import "github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"

// Supported reports whether this build can derive VRF keys.
const Supported = false

// RootAndCache returns xmss.ErrUnsupported: leanVM needs cgo.
func RootAndCache(_ [32]byte, _ xmss.Range) (root [RootSize]byte, cache []byte, err error) {
	return root, nil, xmss.ErrUnsupported
}

// CacheSize returns xmss.ErrUnsupported: leanVM needs cgo.
func CacheSize(_ xmss.Range) (int, error) {
	return 0, xmss.ErrUnsupported
}

// VerifyCache returns xmss.ErrUnsupported: leanVM needs cgo.
func VerifyCache(_ [32]byte, _ [RootSize]byte, _ []byte) error {
	return xmss.ErrUnsupported
}
