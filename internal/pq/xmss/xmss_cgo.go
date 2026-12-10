//go:build cgo

package xmss

import (
	"fmt"

	leanpq "leanvm.org/go"
)

// Supported reports whether this build can derive leanXMSS keys.
const Supported = true

// secretKey builds the key of a seed over a range of leaves. The caller closes it.
func secretKey(seed [32]byte, leaves Range) (*leanpq.XmssSecretKey, error) {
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
func PublicKey(seed [32]byte, leaves Range) ([PublicKeySize]byte, error) {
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

// PublicKeyAndCache also returns the tree cache of the key: its range and the lowest level
// of its tree the key stores. Its length depends on the range alone, see CacheSize.
func PublicKeyAndCache(seed [32]byte, leaves Range) (pubkey [PublicKeySize]byte, cache []byte, err error) {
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

	return pubkey, cache, nil
}

// CacheSize is the length in bytes of the tree cache of a key over a range of leaves. It
// builds a key over the range to measure it.
func CacheSize(leaves Range) (int, error) {
	_, cache, err := PublicKeyAndCache([32]byte{}, leaves)
	if err != nil {
		return 0, err
	}

	return len(cache), nil
}

// VerifyCache reports whether cache loads for seed and pubkey.
func VerifyCache(seed [32]byte, pubkey [PublicKeySize]byte, cache []byte) error {
	key, err := leanpq.XmssSecretKeyFromCacheBytes(seed, pubkey, cache)
	if err != nil {
		return fmt.Errorf("load leanXMSS tree cache: %w", err)
	}

	key.Close()

	return nil
}

// Sign signs message at a leaf of the key of seed over a range of leaves. The leaf is in
// the range. A leaf signs one message only: signing two with it reveals the key.
func Sign(seed [32]byte, leaves Range, message [MessageSize]byte, leaf uint32) ([SignatureSize]byte, error) {
	if !leaves.Contains(leaf) {
		return [SignatureSize]byte{}, fmt.Errorf("leaf %d is not in the leaves %s of the key", leaf, leaves)
	}

	key, err := secretKey(seed, leaves)
	if err != nil {
		return [SignatureSize]byte{}, err
	}
	defer key.Close()

	signature, err := key.Sign(message, leaf)
	if err != nil {
		return [SignatureSize]byte{}, fmt.Errorf("leanXMSS signature at leaf %d: %w", leaf, err)
	}

	return signature, nil
}

// Verify reports whether signature is one of pubkey on message.
func Verify(pubkey [PublicKeySize]byte, message [MessageSize]byte, signature [SignatureSize]byte) error {
	if err := leanpq.XmssVerify(pubkey, message, signature); err != nil {
		return fmt.Errorf("verify leanXMSS signature: %w", err)
	}

	return nil
}
