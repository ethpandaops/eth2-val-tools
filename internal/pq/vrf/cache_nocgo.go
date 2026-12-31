//go:build !cgo

package vrf

import (
	"errors"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

func verifyKeystoreCache(_ []byte, _ Value, _ [32]byte, _ pq.Range) error {
	return errors.New("VRF keystore cache verification requires cgo")
}
