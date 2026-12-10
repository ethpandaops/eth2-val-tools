//go:build !cgo

package xmss

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

func TestUnsupported(t *testing.T) {
	require.False(t, Supported)

	seed := [32]byte{1}

	tests := []struct {
		name string
		call func() error
	}{
		{
			name: "PublicKey",
			call: func() error {
				pubkey, err := PublicKey(seed, pq.Range{Last: 15})
				assert.Zero(t, pubkey)

				return err
			},
		},
		{
			name: "PublicKeyAndCache",
			call: func() error {
				pubkey, cache, err := PublicKeyAndCache(seed, pq.Range{Last: 15})
				assert.Zero(t, pubkey)
				assert.Nil(t, cache)

				return err
			},
		},
		{
			name: "VerifyCache",
			call: func() error {
				return VerifyCache(seed, [PublicKeySize]byte{}, make([]byte, CacheSize(pq.Range{Last: 15})))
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
