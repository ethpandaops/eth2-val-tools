//go:build cgo

package xmss

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// The xmss seed of account m/5326/3600/1/0/0 (mainnet validator 0) of the ERC-8517 seed
// vectors, and its leanXMSS public key over the leaves 0 to 15 as leanVM 0.23.0-beta.3
// builds it.
const (
	testSeed   = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testPubkey = "a7bf79c61f70c4fa58f1ada34499a949a72a7b582800e8e0ff40c6fe75454b44d343a50f126e1d06"
)

var testLeaves = pq.Range{First: 0, Last: 15}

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

	// A key over another range is another key: both halves of the public key differ.
	for _, leaves := range []pq.Range{{First: 0, Last: 16}, {First: 1, Last: 15}, {First: 0, Last: 0}} {
		other, err := PublicKey(seed, leaves)
		require.NoError(t, err)
		assert.NotEqual(t, pubkey[:20], other[:20], "root over %s", leaves)
		assert.NotEqual(t, pubkey[20:], other[20:], "public parameter over %s", leaves)
	}

	otherSeed := seed
	otherSeed[0] ^= 1

	other, err := PublicKey(otherSeed, testLeaves)
	require.NoError(t, err)
	assert.NotEqual(t, pubkey, other, "another seed has another public key")

	_, err = PublicKey(seed, pq.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")
}

func TestPublicKeyAndCache(t *testing.T) {
	seed := hex32(t, testSeed)

	ranges := []pq.Range{
		testLeaves,
		{First: 0, Last: 0},
		{First: 1000, Last: 1100},
		{First: 0, Last: 4095},
		{First: 5000, Last: 9000},
		{First: math.MaxUint32 - 2000, Last: math.MaxUint32},
	}

	for _, leaves := range ranges {
		t.Run(leaves.String(), func(t *testing.T) {
			pubkey, cache, err := PublicKeyAndCache(seed, leaves)
			require.NoError(t, err)
			require.Len(t, cache, CacheSize(leaves))

			// The cache starts with the range of the key.
			assert.Equal(t, leaves.First, binary.LittleEndian.Uint32(cache))
			assert.Equal(t, leaves.Last, binary.LittleEndian.Uint32(cache[4:]))

			alone, err := PublicKey(seed, leaves)
			require.NoError(t, err)
			assert.Equal(t, alone, pubkey)

			require.NoError(t, VerifyCache(seed, pubkey, cache))

			_, again, err := PublicKeyAndCache(seed, leaves)
			require.NoError(t, err)
			assert.Equal(t, cache, again, "the tree cache is deterministic")
		})
	}

	pubkey, _, err := PublicKeyAndCache(seed, testLeaves)
	require.NoError(t, err)
	assert.Equal(t, testPubkey, hex.EncodeToString(pubkey[:]))

	_, _, err = PublicKeyAndCache(seed, pq.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")
}

func TestVerifyCache(t *testing.T) {
	seed := hex32(t, testSeed)
	leaves := pq.Range{First: 100, Last: 5000}

	pubkey, cache, err := PublicKeyAndCache(seed, leaves)
	require.NoError(t, err)

	otherSeed := seed
	otherSeed[31] ^= 1

	otherPubkey := pubkey
	otherPubkey[0] ^= 1

	otherParam := pubkey
	otherParam[PublicKeySize-1] ^= 1

	flipped := func(offset int) []byte {
		out := make([]byte, len(cache))
		copy(out, cache)
		out[offset] ^= 1

		return out
	}

	tests := []struct {
		name   string
		seed   [32]byte
		pubkey [PublicKeySize]byte
		cache  []byte
		valid  bool
	}{
		{name: "valid", seed: seed, pubkey: pubkey, cache: cache, valid: true},
		{name: "other first leaf", seed: seed, pubkey: pubkey, cache: flipped(0)},
		{name: "other last leaf", seed: seed, pubkey: pubkey, cache: flipped(4)},
		{name: "flipped first node", seed: seed, pubkey: pubkey, cache: flipped(8)},
		{name: "flipped middle byte", seed: seed, pubkey: pubkey, cache: flipped(len(cache) / 2)},
		{name: "flipped last byte", seed: seed, pubkey: pubkey, cache: flipped(len(cache) - 1)},
		{name: "other root", seed: seed, pubkey: otherPubkey, cache: cache},
		{name: "other public parameter", seed: seed, pubkey: otherParam, cache: cache},
		{name: "other seed", seed: otherSeed, pubkey: pubkey, cache: cache},
		{name: "truncated", seed: seed, pubkey: pubkey, cache: cache[:len(cache)-1]},
		{name: "a node too many", seed: seed, pubkey: pubkey, cache: append(flipped(8), make([]byte, 20)...)},
		{name: "empty", seed: seed, pubkey: pubkey, cache: nil},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := VerifyCache(test.seed, test.pubkey, test.cache)
			if test.valid {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, "load leanXMSS tree cache")
		})
	}
}

func TestSecretKey(t *testing.T) {
	seed := hex32(t, testSeed)
	leaves := pq.Range{First: 2, Last: 1100}
	message := [MessageSize]byte{0x42, 1, 2, 3}

	key, err := NewSecretKey(seed, leaves)
	require.NoError(t, err)

	defer key.Close()

	assert.Equal(t, leaves, key.Leaves())

	pubkey, err := key.PublicKey()
	require.NoError(t, err)

	want, cache, err := PublicKeyAndCache(seed, leaves)
	require.NoError(t, err)
	assert.Equal(t, want, pubkey)

	// A key loaded from its tree cache knows its range and signs as the built one.
	loaded, err := LoadSecretKey(seed, pubkey, cache)
	require.NoError(t, err)

	defer loaded.Close()

	assert.Equal(t, leaves, loaded.Leaves())

	for _, leaf := range []uint32{2, 1023, 1024, 1100} {
		signature, err := key.Sign(message, leaf)
		require.NoError(t, err)
		require.NoError(t, Verify(pubkey, message, signature), "leaf %d", leaf)

		again, err := loaded.Sign(message, leaf)
		require.NoError(t, err)
		assert.Equal(t, signature, again, "leaf %d", leaf)

		other := message
		other[0] ^= 1
		require.ErrorContains(t, Verify(pubkey, other, signature), "verify leanXMSS signature")

		otherKey := pubkey
		otherKey[0] ^= 1
		require.Error(t, Verify(otherKey, message, signature))
	}

	for _, leaf := range []uint32{0, 1, 1101, math.MaxUint32} {
		_, err := key.Sign(message, leaf)
		require.EqualError(t, err, fmt.Sprintf("leaf %d is not in the leaves 2:1100 of the key", leaf))
	}

	_, err = NewSecretKey(seed, pq.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")

	cache[len(cache)-1] ^= 1

	_, err = LoadSecretKey(seed, pubkey, cache)
	require.ErrorContains(t, err, "load leanXMSS tree cache")
}
