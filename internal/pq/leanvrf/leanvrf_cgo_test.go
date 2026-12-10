//go:build cgo

package leanvrf

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// A seed and the root of its VRF key over testSlots.
const (
	testSeed = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testRoot = "1a2c21b4c60df8c8ccc7a2450a3e1003e399a230950a0f0b3cefc64ce2ca1ae7a6111ecd"
)

var testSlots = xmss.Range{First: 0, Last: 15}

func seed32(t *testing.T) [32]byte {
	t.Helper()

	raw, err := hex.DecodeString(testSeed)
	require.NoError(t, err)

	return [32]byte(raw)
}

func TestSupported(t *testing.T) {
	require.True(t, Supported)
}

func TestRootAndCache(t *testing.T) {
	seed := seed32(t)

	root, cache, err := RootAndCache(seed, testSlots)
	require.NoError(t, err)
	assert.Equal(t, testRoot, hex.EncodeToString(root[:]))
	require.NoError(t, VerifyCache(seed, root, cache))

	size, err := CacheSize(testSlots)
	require.NoError(t, err)
	require.Len(t, cache, size)

	againRoot, againCache, err := RootAndCache(seed, testSlots)
	require.NoError(t, err)
	assert.Equal(t, root, againRoot, "the root is deterministic")
	assert.Equal(t, cache, againCache, "the cache is deterministic")

	wide := xmss.Range{First: 0, Last: 1023}

	wideRoot, wideCache, err := RootAndCache(seed, wide)
	require.NoError(t, err)
	assert.NotEqual(t, root, wideRoot, "slots %s have another root", wide)

	wideSize, err := CacheSize(wide)
	require.NoError(t, err)
	require.Len(t, wideCache, wideSize, "the size of the cache depends on the slots alone")

	other := seed
	other[0] ^= 1

	otherRoot, _, err := RootAndCache(other, testSlots)
	require.NoError(t, err)
	assert.NotEqual(t, root, otherRoot, "another seed has another root")

	_, _, err = RootAndCache(seed, xmss.Range{First: 2, Last: 1})
	require.ErrorContains(t, err, "the last index is before the first")

	_, err = CacheSize(xmss.Range{First: 2, Last: 1})
	require.Error(t, err)
}

func TestVerifyCache(t *testing.T) {
	seed := seed32(t)

	root, cache, err := RootAndCache(seed, testSlots)
	require.NoError(t, err)

	otherSeed := seed
	otherSeed[31] ^= 1

	otherRoot := root
	otherRoot[0] ^= 1

	require.ErrorContains(t, VerifyCache(otherSeed, root, cache), "load VRF cache")
	require.ErrorContains(t, VerifyCache(seed, otherRoot, cache), "load VRF cache")
	require.ErrorContains(t, VerifyCache(seed, root, cache[:len(cache)-1]), "load VRF cache")
	require.ErrorContains(t, VerifyCache(seed, root, nil), "load VRF cache")
}
