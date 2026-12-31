//go:build cgo

package xmss

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// Exercise singleton keys, partial and whole cache nodes, and multiple cache nodes.
var leanVMRanges = []pq.Range{{}, {Last: 1}, {Last: 3}, {Last: 15}, {Last: 511}, {Last: 1023}, {Last: 2047}, {Last: 8191}}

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
