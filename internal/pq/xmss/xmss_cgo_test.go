//go:build cgo

package xmss

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The xmss seed of account m/5326/3600/1/0/0 (mainnet validator 0) of the ERC-8517 seed
// vectors and its leanXMSS public key over testLeaves.
const (
	testSeed   = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testPubkey = "eda7887e252e0ac24496efa34f3c18c114bbfc26aaa7f6f59ae068728855cde9f690a569"
)

var testLeaves = Range{First: 0, Last: 15}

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

	pubkey, err := PublicKey(seed, testLeaves)
	require.NoError(t, err)
	assert.Equal(t, testPubkey, hex.EncodeToString(pubkey[:]))

	again, err := PublicKey(seed, testLeaves)
	require.NoError(t, err)
	assert.Equal(t, pubkey, again, "the public key is deterministic")

	for _, leaves := range []Range{{First: 0, Last: 31}, {First: 1, Last: 15}, {First: 0, Last: 0}} {
		other, err := PublicKey(seed, leaves)
		require.NoError(t, err)
		assert.NotEqual(t, pubkey, other, "leaves %s have another public key", leaves)
	}

	seed[0] ^= 1

	other, err := PublicKey(seed, testLeaves)
	require.NoError(t, err)
	assert.NotEqual(t, pubkey, other, "another seed has another public key")

	_, err = PublicKey(seed, Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")
}

func TestPublicKeyAndCache(t *testing.T) {
	seed := hex32(t, testSeed)

	pubkey, cache, err := PublicKeyAndCache(seed, testLeaves)
	require.NoError(t, err)
	assert.Equal(t, testPubkey, hex.EncodeToString(pubkey[:]))
	require.NoError(t, VerifyCache(seed, pubkey, cache))

	size, err := CacheSize(testLeaves)
	require.NoError(t, err)
	require.Len(t, cache, size)

	_, again, err := PublicKeyAndCache(seed, testLeaves)
	require.NoError(t, err)
	assert.Equal(t, cache, again, "the tree cache is deterministic")

	wide := Range{First: 0, Last: 65535}

	_, wideCache, err := PublicKeyAndCache(seed, wide)
	require.NoError(t, err)

	wideSize, err := CacheSize(wide)
	require.NoError(t, err)
	require.Len(t, wideCache, wideSize, "the size of the cache depends on the leaves alone")
	assert.Greater(t, wideSize, size)

	_, _, err = PublicKeyAndCache(seed, Range{First: 2, Last: 1})
	require.Error(t, err)

	_, err = CacheSize(Range{First: 2, Last: 1})
	require.Error(t, err)
}

func TestVerifyCache(t *testing.T) {
	seed := hex32(t, testSeed)

	pubkey, cache, err := PublicKeyAndCache(seed, testLeaves)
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
		pubkey  [PublicKeySize]byte
		cache   []byte
		wantErr bool
	}{
		{name: "valid", seed: seed, pubkey: pubkey, cache: cache},
		{name: "flipped first byte", seed: seed, pubkey: pubkey, cache: flipped(0), wantErr: true},
		{name: "flipped last byte", seed: seed, pubkey: pubkey, cache: flipped(len(cache) - 1), wantErr: true},
		{name: "other public key", seed: seed, pubkey: otherPubkey, cache: cache, wantErr: true},
		{name: "other seed", seed: otherSeed, pubkey: pubkey, cache: cache, wantErr: true},
		{name: "truncated", seed: seed, pubkey: pubkey, cache: cache[:len(cache)-1], wantErr: true},
		{name: "empty", seed: seed, pubkey: pubkey, cache: nil, wantErr: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := VerifyCache(test.seed, test.pubkey, test.cache)
			if !test.wantErr {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, "load leanXMSS tree cache")
		})
	}
}

func TestSignAndVerify(t *testing.T) {
	seed := hex32(t, testSeed)
	message := [MessageSize]byte{1, 2, 3}

	pubkey, err := PublicKey(seed, testLeaves)
	require.NoError(t, err)

	signature, err := Sign(seed, testLeaves, message, 0)
	require.NoError(t, err)
	require.NoError(t, Verify(pubkey, message, signature))

	again, err := Sign(seed, testLeaves, message, 0)
	require.NoError(t, err)
	assert.Equal(t, signature, again, "a signature is deterministic")

	last, err := Sign(seed, testLeaves, message, testLeaves.Last)
	require.NoError(t, err)
	require.NoError(t, Verify(pubkey, message, last))
	assert.NotEqual(t, signature, last)

	otherMessage := message
	otherMessage[0] ^= 1

	require.ErrorContains(t, Verify(pubkey, otherMessage, signature), "verify leanXMSS signature")

	otherPubkey := pubkey
	otherPubkey[0] ^= 1

	require.Error(t, Verify(otherPubkey, message, signature))

	_, err = Sign(seed, testLeaves, message, testLeaves.Last+1)
	require.ErrorContains(t, err, "leaf 16 is not in the leaves 0:15 of the key")
}
