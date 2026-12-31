//go:build cgo

package vrf

import (
	"fmt"

	leanpq "leanvm.org/go"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

func verifyKeystoreCache(cache []byte, root Value, seed [32]byte, slots pq.Range) error {
	key, err := leanpq.VrfKeyFromCacheBytes(seed, root, cache)
	if err != nil {
		return fmt.Errorf("VRF cache root does not match the keystore: %w", err)
	}
	defer key.Close()
	if slots.Full() {
		return nil
	}
	// A root check alone cannot distinguish a pruned cache with the wrong lifetime.
	for _, slot := range [...]uint32{slots.First, slots.Last} {
		proof, err := key.Proof(slot)
		if err != nil {
			return fmt.Errorf("VRF endpoint proof for slot %d: %w", slot, err)
		}
		if err := leanpq.VrfVerify(root, uint64(slot), proof); err != nil {
			return fmt.Errorf("invalid VRF endpoint proof for slot %d: %w", slot, err)
		}
		if slots.First == slots.Last {
			break
		}
	}
	return nil
}
