//go:build !cgo

package xmss

// Supported reports whether this build can derive leanXMSS keys.
const Supported = false

// PublicKey returns ErrUnsupported: leanXMSS needs cgo.
func PublicKey(_ [32]byte) ([32]byte, error) {
	return [32]byte{}, ErrUnsupported
}

// PublicKeyAndCache returns ErrUnsupported: leanXMSS needs cgo.
func PublicKeyAndCache(_ [32]byte) (pubkey [32]byte, cache []byte, err error) {
	return pubkey, nil, ErrUnsupported
}

// VerifyCache returns ErrUnsupported: leanXMSS needs cgo.
func VerifyCache(_, _ [32]byte, _ []byte) error {
	return ErrUnsupported
}
