package blskey

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync/atomic"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	blsu "github.com/protolambda/bls12-381-util"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/signing"
)

// testSeedHex is the BIP-39 seed of the mnemonic "abandon abandon abandon abandon abandon
// abandon abandon abandon abandon abandon abandon about" with an empty passphrase, which
// is what the classic commands derive from.
const testSeedHex = "5eb00bbddcf069084889a8ab9155568165f5c453ccb85e70811aaed6f6da5fc1" +
	"9a5ac40b389cd370d086206dec8aa6c43daea6690f20ad3d8d48b2d2ce9e38e4"

// oldAccount holds values printed by the old eth2-val-tools binary (commit b02566f) for
// the test mnemonic: `pubkeys` for the pubkey and `deposit-data --fork-version 0x00000000
// --amount 32000000000` with the same mnemonic as withdrawals mnemonic for the rest.
type oldAccount struct {
	account               uint64
	pubkey                string
	withdrawalCredentials string
	depositSignature      string
	depositDataRoot       string
}

var oldAccounts = []oldAccount{
	{
		account: 0,
		pubkey: "b3e445d43871965d890a398f719348a1405ac72e35b92727cc570026f54471af" +
			"7ea7b2040622a8fd0b5bfb2a209b5911",
		withdrawalCredentials: "00eca1f12f398e3ceef109f5f76d8e99f9105e800a90390f1a18895919fd4b3b",
		depositSignature: "91a123edabc90547f7ac0320a4ea2967940f3b1a5bef396d2c36ff2a4cdbf5c1" +
			"17b257983d1044b9e954303b29ce6962006c6a4a5fb68cf97adcc77c7df47cb8" +
			"3ce8a910f921b94e36c94e2ca13054b4d1684562f43075373fe3045ee9b0b364",
		depositDataRoot: "54d660cc52c015c9ceb1816c877c176b5e893a50f50ff10acfd91759448b3516",
	},
	{
		account: 1,
		pubkey: "aeb399bf5648b0e9980c1731824c269631a41320c3d7f730c40587e1a37a5e1c" +
			"8b5755fd90080a7b3fb90d3fd419c0a7",
		withdrawalCredentials: "00477335d95376155e8f46b2fc1f227335fed21c702c9b457306c68b147333d2",
		depositSignature: "a9b0ff772959e12a3bce73e255b1b1845c2bbe1a21e5b04f2c9ab67594560ffa" +
			"3ed78140c4ef44624b01d86ed72d62290e97455f5472516661af7eb92ca873f7" +
			"384887c261e948126860ccd1d299c06681b2850bc4fff7022d0efa9caf168973",
		depositDataRoot: "bd3e75cf9f30ae12feefd4ffc0038fff62d628b35fe426a1eead0f4d736eb8d0",
	},
}

func testSeed(t *testing.T) []byte {
	t.Helper()

	seed, err := hex.DecodeString(testSeedHex)
	require.NoError(t, err)

	return seed
}

func TestPaths(t *testing.T) {
	tests := []struct {
		account    uint64
		signing    string
		withdrawal string
	}{
		{0, "m/12381/3600/0/0/0", "m/12381/3600/0/0"},
		{1, "m/12381/3600/1/0/0", "m/12381/3600/1/0"},
		{4294967295, "m/12381/3600/4294967295/0/0", "m/12381/3600/4294967295/0"},
	}

	for _, tt := range tests {
		t.Run(fmt.Sprintf("account-%d", tt.account), func(t *testing.T) {
			assert.Equal(t, tt.signing, SigningPath(tt.account))
			assert.Equal(t, tt.withdrawal, WithdrawalPath(tt.account))
		})
	}
}

func TestDeriveSigning(t *testing.T) {
	seed := testSeed(t)

	for _, tt := range oldAccounts {
		t.Run(fmt.Sprintf("account-%d", tt.account), func(t *testing.T) {
			key, err := DeriveSigning(seed, tt.account)
			require.NoError(t, err)

			assert.Equal(t, SigningPath(tt.account), key.Path)
			assert.Equal(t, tt.pubkey, hex.EncodeToString(key.Pubkey[:]))
			assert.Equal(t, "0x"+tt.pubkey, key.PubkeyHex())
			assert.NotEqual(t, [32]byte{}, key.Secret)

			// The exported secret is the key the pubkey belongs to.
			var sk blsu.SecretKey

			require.NoError(t, sk.Deserialize(&key.Secret))

			pubkey, err := blsu.SkToPk(&sk)
			require.NoError(t, err)
			assert.Equal(t, key.Pubkey, pubkey.Serialize())

			byPath, err := Derive(seed, SigningPath(tt.account))
			require.NoError(t, err)
			assert.Equal(t, key.Secret, byPath.Secret)
			assert.Equal(t, key.Pubkey, byPath.Pubkey)
		})
	}
}

func TestDeriveWithdrawal(t *testing.T) {
	seed := testSeed(t)

	for _, tt := range oldAccounts {
		t.Run(fmt.Sprintf("account-%d", tt.account), func(t *testing.T) {
			key, err := DeriveWithdrawal(seed, tt.account)
			require.NoError(t, err)

			assert.Equal(t, WithdrawalPath(tt.account), key.Path)

			// BLS withdrawal credentials: 0x00 | sha256(withdrawal pubkey)[1:].
			credentials := sha256.Sum256(key.Pubkey[:])
			credentials[0] = 0x00

			assert.Equal(t, tt.withdrawalCredentials, hex.EncodeToString(credentials[:]))

			signingKey, err := DeriveSigning(seed, tt.account)
			require.NoError(t, err)
			assert.NotEqual(t, signingKey.Pubkey, key.Pubkey)
		})
	}
}

func TestDeriveErrors(t *testing.T) {
	seed := testSeed(t)

	tests := []struct {
		name    string
		seed    []byte
		path    string
		wantErr string
	}{
		{"empty path", seed, "", `failed to derive key for path "": path must not be empty`},
		{"missing master node", seed, "12381/3600/0/0/0", "missing master node"},
		{"invalid child node", seed, "m/12381/x/0", "invalid child node at segment 2"},
		{"short seed", seed[:8], "m/12381/3600/0/0/0", "seed is too short"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			key, err := Derive(tt.seed, tt.path)
			require.Error(t, err)
			assert.Nil(t, key)
			assert.ErrorContains(t, err, "failed to derive key for path")
			assert.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestSign(t *testing.T) {
	seed := testSeed(t)

	domain, err := signing.ComputeDomain(signing.DomainDeposit, phase0.Version{}, phase0.Root{})
	require.NoError(t, err)

	for _, tt := range oldAccounts {
		t.Run(fmt.Sprintf("account-%d", tt.account), func(t *testing.T) {
			key, err := DeriveSigning(seed, tt.account)
			require.NoError(t, err)

			credentials, err := hex.DecodeString(tt.withdrawalCredentials)
			require.NoError(t, err)

			msg := &phase0.DepositMessage{
				PublicKey:             key.Pubkey,
				WithdrawalCredentials: credentials,
				Amount:                32_000_000_000,
			}

			msgRoot, err := signing.HashTreeRoot(msg)
			require.NoError(t, err)

			signingRoot, err := signing.SigningRoot(msgRoot, domain)
			require.NoError(t, err)

			signature := key.Sign(signingRoot)
			assert.Equal(t, tt.depositSignature, hex.EncodeToString(signature[:]))

			var (
				pubkey blsu.Pubkey
				sig    blsu.Signature
			)

			require.NoError(t, pubkey.Deserialize(&key.Pubkey))
			require.NoError(t, sig.Deserialize(&signature))
			assert.True(t, blsu.Verify(&pubkey, signingRoot[:], &sig))

			otherRoot := signingRoot
			otherRoot[0] ^= 0xff

			assert.False(t, blsu.Verify(&pubkey, otherRoot[:], &sig))
			assert.NotEqual(t, signature, key.Sign(otherRoot))

			dataRoot, err := signing.HashTreeRoot(&phase0.DepositData{
				PublicKey:             msg.PublicKey,
				WithdrawalCredentials: msg.WithdrawalCredentials,
				Amount:                msg.Amount,
				Signature:             signature,
			})
			require.NoError(t, err)
			assert.Equal(t, tt.depositDataRoot, hex.EncodeToString(dataRoot[:]))
		})
	}
}

func TestDeriveRange(t *testing.T) {
	seed := testSeed(t)

	tests := []struct {
		name     string
		min, max uint64
		parallel int
		path     func(uint64) string
	}{
		{"signing sequential", 0, 4, 1, SigningPath},
		{"signing parallel", 0, 6, 3, SigningPath},
		{"signing more workers than accounts", 2, 5, 16, SigningPath},
		{"withdrawal offset range", 3, 7, 4, WithdrawalPath},
		{"empty range", 5, 5, 2, SigningPath},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			keys, err := DeriveRange(t.Context(), seed, tt.min, tt.max, tt.parallel, tt.path)
			require.NoError(t, err)
			require.Len(t, keys, int(tt.max-tt.min))

			for i, key := range keys {
				want, err := Derive(seed, tt.path(tt.min+uint64(i)))
				require.NoError(t, err)
				require.NotNil(t, key)

				assert.Equal(t, want.Path, key.Path)
				assert.Equal(t, want.Secret, key.Secret)
				assert.Equal(t, want.Pubkey, key.Pubkey)
				assert.Equal(t, want.Sign([32]byte{1}), key.Sign([32]byte{1}))
			}
		})
	}

	t.Run("matches the old binary", func(t *testing.T) {
		keys, err := DeriveRange(t.Context(), seed, 0, uint64(len(oldAccounts)), 2, SigningPath)
		require.NoError(t, err)
		require.Len(t, keys, len(oldAccounts))

		for i, old := range oldAccounts {
			assert.Equal(t, "0x"+old.pubkey, keys[i].PubkeyHex())
		}
	})
}

func TestDeriveRangeErrors(t *testing.T) {
	seed := testSeed(t)

	tests := []struct {
		name     string
		seed     []byte
		min, max uint64
		parallel int
		path     func(uint64) string
		wantErr  string
	}{
		{"max below min", seed, 5, 4, 1, SigningPath, "invalid account range: max 4 is below min 5"},
		{"zero workers", seed, 0, 4, 0, SigningPath, "invalid number of parallel workers: 0"},
		{"negative workers", seed, 0, 4, -2, SigningPath, "invalid number of parallel workers: -2"},
		{"short seed", seed[:8], 0, 4, 2, SigningPath, "failed to derive key for path"},
		{
			"invalid path", seed, 0, 4, 2,
			func(account uint64) string { return fmt.Sprintf("m/x/%d", account) },
			"invalid child node at segment 1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			keys, err := DeriveRange(t.Context(), tt.seed, tt.min, tt.max, tt.parallel, tt.path)
			require.Error(t, err)
			assert.Nil(t, keys)
			assert.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestDeriveRangeCancellation(t *testing.T) {
	seed := testSeed(t)

	t.Run("already cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		var derived atomic.Int64

		keys, err := DeriveRange(ctx, seed, 0, 1000, 4, func(account uint64) string {
			derived.Add(1)

			return SigningPath(account)
		})
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, keys)
		assert.Zero(t, derived.Load())
	})

	t.Run("cancelled while deriving", func(t *testing.T) {
		for _, parallel := range []int{1, 4} {
			t.Run(fmt.Sprintf("workers-%d", parallel), func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()

				const (
					total       = 1 << 20
					cancelAfter = 3
				)

				var derived atomic.Int64

				keys, err := DeriveRange(ctx, seed, 0, total, parallel,
					func(account uint64) string {
						if derived.Add(1) == cancelAfter {
							cancel()
						}

						return SigningPath(account)
					})
				require.ErrorIs(t, err, context.Canceled)
				assert.Nil(t, keys)
				// Workers that were already running finish their key, nothing new starts.
				assert.LessOrEqual(t, derived.Load(), int64(cancelAfter+parallel))
			})
		}
	})

	t.Run("cancelled during the last key", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		keys, err := DeriveRange(ctx, seed, 0, 1, 1, func(account uint64) string {
			cancel()

			return SigningPath(account)
		})
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, keys)
	})
}
