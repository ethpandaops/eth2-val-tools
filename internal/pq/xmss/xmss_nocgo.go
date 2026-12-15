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

// SecretKey is a leanXMSS key that signs. A build without cgo has none.
type SecretKey struct{}

// NewSecretKey returns ErrUnsupported: leanXMSS needs cgo.
func NewSecretKey(_ [32]byte, _ pq.Range) (*SecretKey, error) {
	return nil, ErrUnsupported
}

// LoadSecretKey returns ErrUnsupported: leanXMSS needs cgo.
func LoadSecretKey(_ [32]byte, _ [PublicKeySize]byte, _ []byte) (*SecretKey, error) {
	return nil, ErrUnsupported
}

// Leaves returns no range: a build without cgo has no key.
func (*SecretKey) Leaves() pq.Range {
	return pq.Range{}
}

// PublicKey returns ErrUnsupported: leanXMSS needs cgo.
func (*SecretKey) PublicKey() ([PublicKeySize]byte, error) {
	return [PublicKeySize]byte{}, ErrUnsupported
}

// Sign returns ErrUnsupported: leanXMSS needs cgo.
func (*SecretKey) Sign(_ [MessageSize]byte, _ uint32) ([SignatureSize]byte, error) {
	return [SignatureSize]byte{}, ErrUnsupported
}

// Close does nothing: a build without cgo has no key.
func (*SecretKey) Close() {}

// Verify returns ErrUnsupported: leanXMSS needs cgo.
func Verify(_ [PublicKeySize]byte, _ [MessageSize]byte, _ [SignatureSize]byte) error {
	return ErrUnsupported
}
