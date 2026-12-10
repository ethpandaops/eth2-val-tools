//go:build !cgo

package xmss

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestUnsupported(t *testing.T) {
	require.False(t, Supported)

	seed := [32]byte{1}
	leaves := Range{First: 0, Last: 15}

	tests := []struct {
		name string
		call func() error
	}{
		{
			name: "PublicKey",
			call: func() error {
				pubkey, err := PublicKey(seed, leaves)
				assert.Zero(t, pubkey)

				return err
			},
		},
		{
			name: "PublicKeyAndCache",
			call: func() error {
				pubkey, cache, err := PublicKeyAndCache(seed, leaves)
				assert.Zero(t, pubkey)
				assert.Nil(t, cache)

				return err
			},
		},
		{
			name: "CacheSize",
			call: func() error {
				size, err := CacheSize(leaves)
				assert.Zero(t, size)

				return err
			},
		},
		{
			name: "VerifyCache",
			call: func() error {
				return VerifyCache(seed, [PublicKeySize]byte{}, make([]byte, 26))
			},
		},
		{
			name: "Sign",
			call: func() error {
				signature, err := Sign(seed, leaves, [MessageSize]byte{}, 0)
				assert.Zero(t, signature)

				return err
			},
		},
		{
			name: "Verify",
			call: func() error {
				return Verify([PublicKeySize]byte{}, [MessageSize]byte{}, [SignatureSize]byte{})
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.ErrorIs(t, test.call(), ErrUnsupported)
		})
	}
}

func TestUnsupportedMessage(t *testing.T) {
	assert.EqualError(t, ErrUnsupported, "this build has no leanXMSS support: rebuild with cgo")
}
