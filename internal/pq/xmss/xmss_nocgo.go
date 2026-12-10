//go:build !cgo

package xmss

// Supported reports whether this build can derive leanXMSS keys.
const Supported = false

// PublicKey returns ErrUnsupported: leanXMSS needs cgo.
func PublicKey(_ [32]byte, _ Range) ([PublicKeySize]byte, error) {
	return [PublicKeySize]byte{}, ErrUnsupported
}

// PublicKeyAndCache returns ErrUnsupported: leanXMSS needs cgo.
func PublicKeyAndCache(_ [32]byte, _ Range) (pubkey [PublicKeySize]byte, cache []byte, err error) {
	return pubkey, nil, ErrUnsupported
}

// CacheSize returns ErrUnsupported: leanXMSS needs cgo.
func CacheSize(_ Range) (int, error) {
	return 0, ErrUnsupported
}

// VerifyCache returns ErrUnsupported: leanXMSS needs cgo.
func VerifyCache(_ [32]byte, _ [PublicKeySize]byte, _ []byte) error {
	return ErrUnsupported
}

// Sign returns ErrUnsupported: leanXMSS needs cgo.
func Sign(_ [32]byte, _ Range, _ [MessageSize]byte, _ uint32) ([SignatureSize]byte, error) {
	return [SignatureSize]byte{}, ErrUnsupported
}

// Verify returns ErrUnsupported: leanXMSS needs cgo.
func Verify(_ [PublicKeySize]byte, _ [MessageSize]byte, _ [SignatureSize]byte) error {
	return ErrUnsupported
}
