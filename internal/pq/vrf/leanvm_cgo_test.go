//go:build cgo

package vrf_test

import (
	"encoding/hex"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	leanpq "leanvm.org/go"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

// leanVMRanges are ranges of every shape the tree treats differently: one slot, ranges
// inside one secret batch, ranges that end inside a batch and inside a node of the
// cached layer, ranges of whole nodes, and both ends of the tree.
var leanVMRanges = []pq.Range{
	{First: 0, Last: 0},
	{First: 7, Last: 7},
	{First: 0, Last: 1},
	{First: 5, Last: 6},
	{First: 0, Last: 2},
	{First: 1000, Last: 1999},
	{First: 1020, Last: 1030},
	{First: 0, Last: 1023},
	{First: 0, Last: 1024},
	{First: 0, Last: 65535},
	{First: 123456, Last: 234567},
	{First: 1 << 20, Last: 1<<21 - 1},
	{First: 0, Last: 1<<20 + 17},
	{First: 0x103f0, Last: 0x40810},
	{First: math.MaxUint32 - 300, Last: math.MaxUint32},
	{First: math.MaxUint32 - 1<<18, Last: math.MaxUint32},
}

// TestKeyIsLeanVMs requires that the root and the cache of a key are byte for byte
// what leanVM builds for the same seed and range, that leanVM loads the cache, and that
// a proof of the key leanVM loaded opens the first and the last slot under the root.
func TestKeyIsLeanVMs(t *testing.T) {
	for _, seedHex := range []string{seedA, seedB} {
		seed := bytes32(t, seedHex)

		for _, slots := range leanVMRanges {
			t.Run(seedHex[:8]+" "+slots.String(), func(t *testing.T) {
				t.Parallel()

				want, err := leanpq.VrfKeyFromSeedPruned(seed, slots.First, slots.Last)
				require.NoError(t, err)

				defer want.Close()

				wantRoot, err := want.Root()
				require.NoError(t, err)

				wantCache, err := want.CacheBytes()
				require.NoError(t, err)

				got, err := vrf.ComputeKey(t.Context(), seed, slots)
				require.NoError(t, err)
				assert.Equal(t, hex.EncodeToString(wantRoot[:]), hex.EncodeToString(got.Root[:]))
				assert.Equal(t, wantCache, got.Cache)
				assert.Len(t, got.Cache, vrf.CacheSize(slots))

				loaded, err := leanpq.VrfKeyFromCacheBytes(seed, got.Root, got.Cache)
				require.NoError(t, err)

				defer loaded.Close()

				for _, slot := range []uint32{slots.First, slots.Last} {
					proof, err := loaded.Proof(slot)
					require.NoError(t, err)
					require.NoError(t, leanpq.VrfVerify(got.Root, uint64(slot), proof))
					assert.Equal(t, vrf.Secret(seed, uint64(slot)), vrf.Value(proof[:vrf.ValueSize]))
				}
			})
		}
	}
}
