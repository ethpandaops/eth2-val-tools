//go:build cgo

package xmss

import (
	"encoding/hex"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// leanVMRanges are ranges of every shape the tree treats differently: one leaf, ranges
// inside one node of the cache, ranges that end inside nodes at one end or both, ranges
// of whole nodes, and both ends of the tree.
var leanVMRanges = []pq.Range{
	{First: 0, Last: 0},
	{First: 7, Last: 7},
	{First: 0, Last: 15},
	{First: 5, Last: 6},
	{First: 0, Last: 2},
	{First: 1020, Last: 1030},
	{First: 0, Last: 1023},
	{First: 0, Last: 1024},
	{First: 1024, Last: 4095},
	{First: 100, Last: 5000},
	{First: 0x103f0, Last: 0x10810},
	{First: 0, Last: 1<<13 - 1},
	{First: math.MaxUint32 - 300, Last: math.MaxUint32},
	{First: math.MaxUint32 - 4095, Last: math.MaxUint32},
}

// TestKeyIsLeanVMs requires that the public key and the tree cache of a key are byte for
// byte what leanVM builds for the same seed and range, and that leanVM loads the cache.
func TestKeyIsLeanVMs(t *testing.T) {
	seeds := []string{testSeed, "543fc5a4d86e79a434e9741770f7ee17c25bdc31be8d61436d7f9836538b03df"}

	for _, seedHex := range seeds {
		seed := hex32(t, seedHex)

		for _, leaves := range leanVMRanges {
			t.Run(seedHex[:8]+" "+leaves.String(), func(t *testing.T) {
				t.Parallel()

				wantPubkey, wantCache, err := PublicKeyAndCache(seed, leaves)
				require.NoError(t, err)

				got, err := ComputeKey(t.Context(), seed, leaves)
				require.NoError(t, err)
				assert.Equal(t, hex.EncodeToString(wantPubkey[:]), hex.EncodeToString(got.PublicKey[:]))
				assert.Equal(t, wantCache, got.Cache)

				require.NoError(t, VerifyCache(seed, got.PublicKey, got.Cache))
			})
		}
	}
}
