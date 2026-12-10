//go:build cgo

package leanvrf

import (
	"fmt"

	leanpq "leanvm.org/go"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// Supported reports whether this build can derive VRF keys.
const Supported = true

// RootAndCache returns the root of the VRF key of a vrf seed over a range of slots, and
// the cache of the key. The length of the cache depends on the range alone, see CacheSize.
func RootAndCache(seed [32]byte, slots xmss.Range) (root [RootSize]byte, cache []byte, err error) {
	if err := slots.Validate(); err != nil {
		return root, nil, err
	}

	var key *leanpq.VrfKey

	if slots.Full() {
		key, err = leanpq.VrfKeyFromSeed(seed)
	} else {
		key, err = leanpq.VrfKeyFromSeedPruned(seed, slots.First, slots.Last)
	}

	if err != nil {
		return root, nil, fmt.Errorf("create VRF key over slots %s: %w", slots, err)
	}
	defer key.Close()

	if root, err = key.Root(); err != nil {
		return root, nil, fmt.Errorf("VRF root: %w", err)
	}

	if cache, err = key.CacheBytes(); err != nil {
		return root, nil, fmt.Errorf("VRF cache: %w", err)
	}

	return root, cache, nil
}

// CacheSize is the length in bytes of the cache of a key over a range of slots. It builds
// a key over the range to measure it.
func CacheSize(slots xmss.Range) (int, error) {
	_, cache, err := RootAndCache([32]byte{}, slots)
	if err != nil {
		return 0, err
	}

	return len(cache), nil
}

// VerifyCache reports whether cache loads for seed and root.
func VerifyCache(seed [32]byte, root [RootSize]byte, cache []byte) error {
	key, err := leanpq.VrfKeyFromCacheBytes(seed, root, cache)
	if err != nil {
		return fmt.Errorf("load VRF cache: %w", err)
	}

	key.Close()

	return nil
}
