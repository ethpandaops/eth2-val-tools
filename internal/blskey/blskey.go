// Package blskey derives BLS12-381 keys along EIP-2334 paths (EIP-2333 key trees) and
// signs with them.
package blskey

import (
	"context"
	"encoding/hex"
	"fmt"

	blshd "github.com/protolambda/bls12-381-hd"
	blsu "github.com/protolambda/bls12-381-util"
	"golang.org/x/sync/errgroup"
)

// Key is a BLS12-381 key derived along an EIP-2334 path. Keys are created by the Derive
// functions; a Key built any other way cannot sign.
type Key struct {
	// Path is the EIP-2334 derivation path of the key.
	Path string
	// Secret is the serialized secret key (big-endian scalar).
	Secret [32]byte
	// Pubkey is the compressed public key.
	Pubkey [48]byte

	sk blsu.SecretKey
}

// SigningPath is the EIP-2334 path of the signing key of a validator account.
func SigningPath(account uint64) string {
	return fmt.Sprintf("m/12381/3600/%d/0/0", account)
}

// WithdrawalPath is the EIP-2334 path of the withdrawal key of a validator account.
func WithdrawalPath(account uint64) string {
	return fmt.Sprintf("m/12381/3600/%d/0", account)
}

// Derive derives the key at an EIP-2334 path from a BIP-39 seed.
func Derive(seed []byte, path string) (*Key, error) {
	secret, err := blshd.SecretKeyFromHD(seed, path)
	if err != nil {
		return nil, fmt.Errorf("failed to derive key for path %q: %w", path, err)
	}

	key := &Key{
		Path:   path,
		Secret: *secret,
	}

	if err := key.sk.Deserialize(secret); err != nil {
		return nil, fmt.Errorf("failed to decode derived secret key: %w", err)
	}

	pubkey, err := blsu.SkToPk(&key.sk)
	if err != nil {
		return nil, fmt.Errorf("failed to compute pubkey: %w", err)
	}

	key.Pubkey = pubkey.Serialize()

	return key, nil
}

// DeriveSigning derives the signing key of a validator account.
func DeriveSigning(seed []byte, account uint64) (*Key, error) {
	return Derive(seed, SigningPath(account))
}

// DeriveWithdrawal derives the withdrawal key of a validator account.
func DeriveWithdrawal(seed []byte, account uint64) (*Key, error) {
	return Derive(seed, WithdrawalPath(account))
}

// DeriveRange derives keys for accounts [minAccount, maxAccount) with at most parallel
// workers, result[i] is account minAccount+i. Stops early when ctx is cancelled.
func DeriveRange(
	ctx context.Context,
	seed []byte,
	minAccount, maxAccount uint64,
	parallel int,
	path func(account uint64) string,
) ([]*Key, error) {
	if maxAccount < minAccount {
		return nil, fmt.Errorf("invalid account range: max %d is below min %d",
			maxAccount, minAccount)
	}

	if parallel <= 0 {
		return nil, fmt.Errorf("invalid number of parallel workers: %d", parallel)
	}

	keys := make([]*Key, maxAccount-minAccount)

	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(parallel)

	for account := minAccount; account < maxAccount; account++ {
		// Go blocks while all workers are busy, so this check runs once per free worker.
		if gctx.Err() != nil {
			break
		}

		g.Go(func() error {
			if err := gctx.Err(); err != nil {
				return err
			}

			key, err := Derive(seed, path(account))
			if err != nil {
				return err
			}

			keys[account-minAccount] = key

			return nil
		})
	}

	if err := g.Wait(); err != nil {
		return nil, err
	}

	// The loop can stop on a cancelled ctx before any worker has seen it.
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	return keys, nil
}

// Sign signs a signing root with the key.
func (k *Key) Sign(signingRoot [32]byte) [96]byte {
	return blsu.Sign(&k.sk, signingRoot[:]).Serialize()
}

// PubkeyHex is the public key as "0x" followed by lowercase hex.
func (k *Key) PubkeyHex() string {
	return "0x" + hex.EncodeToString(k.Pubkey[:])
}
