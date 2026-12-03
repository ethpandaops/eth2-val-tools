//go:build cgo

package xmss

import (
	"fmt"

	leanpq "leanvm.org/go"
)

// Supported reports whether this build can derive leanXMSS keys.
const Supported = true

// The bottom trees kept in a tree cache are those of these two leaves.
const (
	cacheLeafA = uint32(1 << 15)
	cacheLeafB = uint32(1<<15 + 1<<29 + 1<<30)
)

// PublicKey returns the leanXMSS public key of an xmss seed.
func PublicKey(seed [32]byte) ([32]byte, error) {
	var pubkey [32]byte

	key, err := leanpq.XmssSecretKeyFromSeed(seed)
	if err != nil {
		return pubkey, fmt.Errorf("create leanXMSS key: %w", err)
	}
	defer key.Close()

	if pubkey, err = key.PublicKey(); err != nil {
		return pubkey, fmt.Errorf("leanXMSS public key: %w", err)
	}

	return pubkey, nil
}

// PublicKeyAndCache also returns the tree cache (top tree and the bottom trees of
// leaves 2^15 and 2^15+2^29+2^30), CacheSize bytes.
func PublicKeyAndCache(seed [32]byte) (pubkey [32]byte, cache []byte, err error) {
	key, err := leanpq.XmssSecretKeyFromSeed(seed)
	if err != nil {
		return pubkey, nil, fmt.Errorf("create leanXMSS key: %w", err)
	}
	defer key.Close()

	if pubkey, err = key.PublicKey(); err != nil {
		return pubkey, nil, fmt.Errorf("leanXMSS public key: %w", err)
	}

	for _, leaf := range [...]uint32{cacheLeafA, cacheLeafB} {
		if err := key.Prepare(leaf); err != nil {
			return pubkey, nil, fmt.Errorf("prepare leanXMSS leaf %d: %w", leaf, err)
		}
	}

	if cache, err = key.CacheBytes(); err != nil {
		return pubkey, nil, fmt.Errorf("leanXMSS tree cache: %w", err)
	}

	if len(cache) != CacheSize {
		return pubkey, nil, fmt.Errorf("tree cache of %d bytes, want %d", len(cache), CacheSize)
	}

	return pubkey, cache, nil
}

// VerifyCache reports whether cache loads for seed and pubkey.
func VerifyCache(seed, pubkey [32]byte, cache []byte) error {
	if len(cache) != CacheSize {
		return fmt.Errorf("tree cache of %d bytes, want %d", len(cache), CacheSize)
	}

	key, err := leanpq.XmssSecretKeyFromCacheBytes(seed, pubkey, cache)
	if err != nil {
		return fmt.Errorf("load leanXMSS tree cache: %w", err)
	}

	key.Close()

	return nil
}
