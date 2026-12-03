//go:build cgo

package xmss

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The xmss seed of account m/5326/3600/1/0/0 (mainnet validator 0) of the ERC-8517 seed
// vectors and its leanXMSS public key, as pinned by the ERC-8519 keystore vectors.
const (
	testSeed   = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testPubkey = "9023e9124c4c6a0af5f47af8c4d042dcb93c2341654d727c3d8ec48199d05b04"
)

func hex32(t *testing.T, s string) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return [32]byte(raw)
}

func TestSupported(t *testing.T) {
	require.True(t, Supported)
}

func TestPublicKey(t *testing.T) {
	seed := hex32(t, testSeed)

	pubkey, err := PublicKey(seed)
	require.NoError(t, err)
	assert.Equal(t, testPubkey, hex.EncodeToString(pubkey[:]))

	again, err := PublicKey(seed)
	require.NoError(t, err)
	assert.Equal(t, pubkey, again, "the public key is deterministic")

	seed[0] ^= 1

	other, err := PublicKey(seed)
	require.NoError(t, err)
	assert.NotEqual(t, pubkey, other, "another seed has another public key")
}

func TestPublicKeyAndCache(t *testing.T) {
	seed := hex32(t, testSeed)

	pubkey, cache, err := PublicKeyAndCache(seed)
	require.NoError(t, err)
	assert.Equal(t, testPubkey, hex.EncodeToString(pubkey[:]))
	require.Len(t, cache, CacheSize)
	require.NoError(t, VerifyCache(seed, pubkey, cache))

	_, again, err := PublicKeyAndCache(seed)
	require.NoError(t, err)
	assert.Equal(t, cache, again, "the tree cache is deterministic")
}

func TestVerifyCache(t *testing.T) {
	seed := hex32(t, testSeed)

	pubkey, cache, err := PublicKeyAndCache(seed)
	require.NoError(t, err)

	otherSeed := seed
	otherSeed[31] ^= 1

	otherPubkey := pubkey
	otherPubkey[0] ^= 1

	flipped := func(offset int) []byte {
		out := make([]byte, len(cache))
		copy(out, cache)
		out[offset] ^= 1

		return out
	}

	tests := []struct {
		name    string
		seed    [32]byte
		pubkey  [32]byte
		cache   []byte
		wantErr string
	}{
		{name: "valid", seed: seed, pubkey: pubkey, cache: cache},
		{
			name: "flipped first byte", seed: seed, pubkey: pubkey, cache: flipped(0),
			wantErr: "load leanXMSS tree cache",
		},
		{
			name: "flipped middle byte", seed: seed, pubkey: pubkey,
			cache:   flipped(CacheSize / 2),
			wantErr: "load leanXMSS tree cache",
		},
		{
			name: "flipped last byte", seed: seed, pubkey: pubkey,
			cache:   flipped(CacheSize - 1),
			wantErr: "load leanXMSS tree cache",
		},
		{
			name: "other public key", seed: seed, pubkey: otherPubkey, cache: cache,
			wantErr: "load leanXMSS tree cache",
		},
		{
			name: "other seed", seed: otherSeed, pubkey: pubkey, cache: cache,
			wantErr: "load leanXMSS tree cache",
		},
		{
			name: "truncated", seed: seed, pubkey: pubkey, cache: cache[:CacheSize-1],
			wantErr: "tree cache of 14695 bytes, want 14696",
		},
		{
			name: "empty", seed: seed, pubkey: pubkey, cache: nil,
			wantErr: "tree cache of 0 bytes, want 14696",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := VerifyCache(test.seed, test.pubkey, test.cache)
			if test.wantErr == "" {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, test.wantErr)
		})
	}
}
