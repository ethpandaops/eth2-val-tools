//go:build !cgo

package xmss

import "github.com/ethpandaops/eth2-val-tools/internal/pq"

// Supported reports whether this build can derive leanXMSS keys.
const Supported = false

// PublicKey returns ErrUnsupported: leanXMSS needs cgo.
func PublicKey(_ [32]byte, _ pq.Range) ([PublicKeySize]byte, error) {
	return [PublicKeySize]byte{}, ErrUnsupported
}

// PublicKeyAndCache returns ErrUnsupported: leanXMSS needs cgo.
func PublicKeyAndCache(
	_ [32]byte, _ pq.Range,
) (pubkey [PublicKeySize]byte, cache []byte, err error) {
	return pubkey, nil, ErrUnsupported
}

// VerifyCache returns ErrUnsupported: leanXMSS needs cgo.
func VerifyCache(_ [32]byte, _ [PublicKeySize]byte, _ []byte) error {
	return ErrUnsupported
}
