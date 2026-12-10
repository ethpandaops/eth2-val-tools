//go:build cgo

package xmss

import (
	"fmt"

	leanpq "leanvm.org/go"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// Supported reports whether this build can derive leanXMSS keys.
const Supported = true

// secretKey builds the key of a seed over a range of leaves. The caller closes it. The
// build runs on one thread and cannot be stopped: it takes about 25 microseconds per
// leaf, which is more than a day for the full range.
func secretKey(seed [32]byte, leaves pq.Range) (*leanpq.XmssSecretKey, error) {
	if err := leaves.Validate(); err != nil {
		return nil, err
	}

	var (
		key *leanpq.XmssSecretKey
		err error
	)

	if leaves.Full() {
		key, err = leanpq.XmssSecretKeyFromSeed(seed)
	} else {
		key, err = leanpq.XmssSecretKeyFromSeedPruned(seed, leaves.First, leaves.Last)
	}

	if err != nil {
		return nil, fmt.Errorf("create leanXMSS key over leaves %s: %w", leaves, err)
	}

	return key, nil
}

// PublicKey returns the leanXMSS public key of an xmss seed over a range of leaves.
func PublicKey(seed [32]byte, leaves pq.Range) ([PublicKeySize]byte, error) {
	var pubkey [PublicKeySize]byte

	key, err := secretKey(seed, leaves)
	if err != nil {
		return pubkey, err
	}
	defer key.Close()

	if pubkey, err = key.PublicKey(); err != nil {
		return pubkey, fmt.Errorf("leanXMSS public key: %w", err)
	}

	return pubkey, nil
}

// PublicKeyAndCache also returns the tree cache of the key as leanVM encodes it,
// CacheSize(leaves) bytes: a validator client loads the key from it instead of building
// the tree.
func PublicKeyAndCache(
	seed [32]byte, leaves pq.Range,
) (pubkey [PublicKeySize]byte, cache []byte, err error) {
	key, err := secretKey(seed, leaves)
	if err != nil {
		return pubkey, nil, err
	}
	defer key.Close()

	if pubkey, err = key.PublicKey(); err != nil {
		return pubkey, nil, fmt.Errorf("leanXMSS public key: %w", err)
	}

	if cache, err = key.CacheBytes(); err != nil {
		return pubkey, nil, fmt.Errorf("leanXMSS tree cache: %w", err)
	}

	if want := CacheSize(leaves); len(cache) != want {
		return pubkey, nil, fmt.Errorf("tree cache of %d bytes, want %d", len(cache), want)
	}

	return pubkey, cache, nil
}

// VerifyCache reports whether cache loads for seed and pubkey. The range of the key is
// part of the cache.
func VerifyCache(seed [32]byte, pubkey [PublicKeySize]byte, cache []byte) error {
	key, err := leanpq.XmssSecretKeyFromCacheBytes(seed, pubkey, cache)
	if err != nil {
		return fmt.Errorf("load leanXMSS tree cache: %w", err)
	}

	key.Close()

	return nil
}
