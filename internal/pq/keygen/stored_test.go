package keygen

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// TestStored reads the keys of a run back.
func TestStored(t *testing.T) {
	requireXMSS(t)

	log, _ := logrustest.NewNullLogger()
	out := t.TempDir()
	cfg := validConfig(out)
	cfg.AccountMin, cfg.AccountMax, cfg.Keystores = 1, 3, false

	gen, err := New(log, cfg, nil, nil)
	require.NoError(t, err)

	_, err = gen.Run(context.Background())
	require.NoError(t, err)

	base := filepath.Join(out, testFingerprint+"-1-validator-g0")
	keys := readFile(t, base+".bin")
	caches := readFile(t, base+".xmss")

	stored, err := OpenStored(out, testSeed(), 1, erc8517.RoleValidator, 0)
	require.NoError(t, err)

	assert.Equal(t, testLeaves, stored.Leaves())

	slots, hasVRF := stored.VRFSlots()
	assert.True(t, hasVRF)
	assert.Equal(t, testSlots, slots)

	for account := uint64(1); account < 3; account++ {
		record := keys[account*KeyRecordSize:][:KeyRecordSize]

		pubkey, err := stored.PublicKey(account)
		require.NoError(t, err)
		assert.Equal(t, record[:40], pubkey[:])

		root, err := stored.VRFRoot(account)
		require.NoError(t, err)
		assert.Equal(t, record[40:], root[:])

		cache, err := stored.TreeCache(account)
		require.NoError(t, err)
		assert.Equal(t, caches[account*testCacheSize:][:testCacheSize], cache)

		// The cache loads as the key of the account.
		seeds, err := erc8517.Derive(testSeed(), 1, erc8517.RoleValidator, account, 0)
		require.NoError(t, err)
		require.NoError(t, xmss.VerifyCache(seeds.XMSS, pubkey, cache))
	}

	// Account 0 is below the accounts of the run, account 3 above.
	for _, account := range []uint64{0, 3, 1000} {
		_, err := stored.PublicKey(account)
		require.EqualError(t, err, base+".bin has no leanXMSS key of account "+
			map[uint64]string{0: "0", 3: "3", 1000: "1000"}[account])

		_, err = stored.VRFRoot(account)
		require.ErrorContains(t, err, ".bin has no VRF key of account ")
	}

	require.NoError(t, stored.Close())

	t.Run("builders have no VRF keys", func(t *testing.T) {
		builders := cfg
		builders.Role, builders.AccountMin, builders.AccountMax = erc8517.RoleBuilder, 0, 1
		builders.XMSSCache = false

		gen, err := New(log, builders, nil, nil)
		require.NoError(t, err)

		_, err = gen.Run(context.Background())
		require.NoError(t, err)

		stored, err := OpenStored(out, testSeed(), 1, erc8517.RoleBuilder, 0)
		require.NoError(t, err)

		defer stored.Close()

		_, hasVRF := stored.VRFSlots()
		assert.False(t, hasVRF)

		_, err = stored.PublicKey(0)
		require.NoError(t, err)

		_, err = stored.VRFRoot(0)
		require.ErrorContains(t, err, "has no VRF key of account 0")

		// The run wrote no tree caches.
		_, err = stored.TreeCache(0)
		require.ErrorContains(t, err, "no leanXMSS tree caches (")
		require.ErrorContains(t, err, "they are written by pq-keys --xmss-cache")
	})

	t.Run("no keys", func(t *testing.T) {
		for _, open := range []func() (*Stored, error){
			func() (*Stored, error) { return OpenStored(t.TempDir(), testSeed(), 1, erc8517.RoleValidator, 0) },
			func() (*Stored, error) { return OpenStored(out, testSeed(), 2, erc8517.RoleValidator, 0) },
			func() (*Stored, error) { return OpenStored(out, testSeed()[:32], 1, erc8517.RoleValidator, 0) },
		} {
			stored, err := open()
			require.ErrorIs(t, err, os.ErrNotExist)
			require.ErrorContains(t, err, "no keys of pq-keys for these accounts: ")
			assert.Nil(t, stored)
		}
	})

	t.Run("broken parameters", func(t *testing.T) {
		tests := []struct {
			name   string
			params string
			keys   bool
			want   string
		}{
			{"not json", "{", true, "failed to decode "},
			{"leanVM 0.23", `{"xmss_leaves":"0:15"}`, true, "is of keys of leanVM 0.23, which are not those of leanVM 0.27"},
			{"another leanVM", `{"leanvm":"0.24","xmss_leaves":"0:15"}`, true, "is of keys of leanVM 0.24"},
			{"pre-generation metadata", `{"leanvm":"0.27","xmss_leaves":"0:15"}`, true, "predate ERC-8517 generations"},
			{"wrong generation", `{"generation":1,"leanvm":"0.27","xmss_leaves":"0:15"}`, true, "stored generation 1 differs"},
			{"no leaves", `{"generation":0,"leanvm":"0.27"}`, true, "bad leanXMSS leaves in "},
			{"reversed leaves", `{"generation":0,"leanvm":"0.27","xmss_leaves":"2:1"}`, true, "bad leanXMSS leaves in "},
			{"unsupported 0.25 leaves", `{"generation":0,"leanvm":"0.25","xmss_leaves":"1:7"}`, true, "must cover 0 through 2^b-1"},
			{"bad slots", `{"generation":0,"leanvm":"0.27","xmss_leaves":"0:15","vrf_slots":"x"}`, true, "bad VRF slots in "},
			{"no key file", `{"generation":0,"leanvm":"0.27","xmss_leaves":"0:15"}`, false, "-1-validator-g0.bin: "},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				dir := t.TempDir()
				base := filepath.Join(dir, testFingerprint+"-1-validator-g0")

				require.NoError(t, os.WriteFile(base+".json", []byte(tt.params), 0o644))

				if tt.keys {
					require.NoError(t, os.WriteFile(base+".bin", nil, 0o644))
				}

				stored, err := OpenStored(dir, testSeed(), 1, erc8517.RoleValidator, 0)
				require.ErrorContains(t, err, tt.want)
				assert.Nil(t, stored)
			})
		}
	})

	t.Run("ranges", func(t *testing.T) {
		dir := t.TempDir()
		base := filepath.Join(dir, testFingerprint+"-1-validator-g0")

		require.NoError(t, os.WriteFile(base+".json",
			[]byte(`{"generation":0,"leanvm":"0.25","xmss_leaves":"full","vrf_slots":"5:9"}`), 0o644))
		require.NoError(t, os.WriteFile(base+".bin", nil, 0o644))

		stored, err := OpenStored(dir, testSeed(), 1, erc8517.RoleValidator, 0)
		require.NoError(t, err)

		defer stored.Close()

		assert.Equal(t, pq.FullRange, stored.Leaves())

		slots, hasVRF := stored.VRFSlots()
		assert.True(t, hasVRF)
		assert.Equal(t, pq.Range{First: 5, Last: 9}, slots)
	})
}
