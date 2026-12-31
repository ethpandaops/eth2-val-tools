//go:build cgo

package erc8519

import (
	"bytes"
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// These are the complete cache files from the ERC-8519 pruned-key vectors.
func TestPrunedCaches(t *testing.T) {
	seed := [32]byte(bytes.Repeat([]byte{0x11}, 32))
	leaves := pq.Range{Last: 3}
	xmssSeed, err := erc8517.XMSSSeed(seed)
	require.NoError(t, err)
	key, err := xmss.ComputeKey(t.Context(), xmssSeed, leaves)
	require.NoError(t, err)
	require.Equal(t, "e286c0b665d14c236e86e5bb44eecb2d059c40fb31264802dba2ecbe51cb73385e36bc95a8d91b54", hex.EncodeToString(key.PublicKey[:]))
	tree, err := xmss.NewTree(xmssSeed, leaves)
	require.NoError(t, err)
	cache, err := tree.KeystoreCache(bytes.Clone(key.Cache), key.PublicKey)
	require.NoError(t, err)
	require.Equal(t, mustHex(t, "010d0000000003000000de475bc0e98c313618e30e17cb34f32e5701ae3e"), cache)
	for _, offset := range []int{0, 4} {
		changed := bytes.Clone(key.Cache)
		changed[offset] ^= 1
		_, err = tree.KeystoreCache(changed, key.PublicKey)
		require.ErrorContains(t, err, "range or length")
	}

	for _, tc := range []struct {
		name        string
		seed        [32]byte
		last        uint32
		root, cache string
	}{
		{"eight slots", seed, 7, "365fafdde7525be731d78ac0bfdafb8cb593515d31a6052319eda46c5613efdb41fd9cb5c8cf4654", "010200000000070000001260209ae35a612583aae5a9c8e70c6b928980ccab93c138cc6250df03b00d54f36f5e877f89ddc69c022e58f5ea471f40b8419894546f44f43ff52a889a27db4ed738c88643c3ff125b3fbd5aa4bab5"},
		{"one slot", [32]byte(mustHex(t, testSecret)), 0, "382188edb4f959de81718ddfd64528126d5283799071f4ea6ed4f7bab0c5593969cc997906c03978", "010000000000000000002c1086c0db76d1011dab13c2c7a38ed009f15b53bc398e37152f7b2cb3dae5678bf85ba415ef3374"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			seed, err := erc8517.VRFSeed(tc.seed)
			require.NoError(t, err)
			slots := pq.Range{Last: tc.last}
			key, err := vrf.ComputeKey(t.Context(), seed, slots)
			require.NoError(t, err)
			require.Equal(t, tc.root, hex.EncodeToString(key.Root[:]))
			cache, err := vrf.KeystoreCache(key.Cache, key.Root, seed, slots)
			require.NoError(t, err)
			require.Equal(t, mustHex(t, tc.cache), cache)
			for _, offset := range []int{0, 4, 8} {
				changed := bytes.Clone(key.Cache)
				changed[offset] ^= 1
				_, err = vrf.KeystoreCache(changed, key.Root, seed, slots)
				require.Error(t, err)
			}
		})
	}
}
