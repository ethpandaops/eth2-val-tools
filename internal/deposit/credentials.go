// Package deposit builds withdrawal credentials and signed deposit data for validator
// accounts.
package deposit

import (
	"crypto/sha256"
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
)

// CredentialType is the prefix byte of withdrawal credentials.
type CredentialType byte

// Withdrawal credential types that deposits can be created for.
const (
	// CredentialBLS commits to a BLS withdrawal key (BLS_WITHDRAWAL_PREFIX).
	CredentialBLS CredentialType = 0x00
	// CredentialExecution withdraws to an execution address
	// (ETH1_ADDRESS_WITHDRAWAL_PREFIX).
	CredentialExecution CredentialType = 0x01
	// CredentialCompounding withdraws to an execution address and compounds
	// (COMPOUNDING_WITHDRAWAL_PREFIX).
	CredentialCompounding CredentialType = 0x02
	// CredentialBuilder is the builder prefix of ePBS (EIP-7732,
	// BUILDER_WITHDRAWAL_PREFIX).
	CredentialBuilder CredentialType = 0xb0
)

// addressOffset is where the execution address starts in address credentials: the
// prefix byte is followed by 11 zero bytes.
const addressOffset = 12

// ParseCredentialType accepts exactly "0x00", "0x01", "0x02", "0xb0".
func ParseCredentialType(s string) (CredentialType, error) {
	switch s {
	case "0x00":
		return CredentialBLS, nil
	case "0x01":
		return CredentialExecution, nil
	case "0x02":
		return CredentialCompounding, nil
	case "0xb0":
		return CredentialBuilder, nil
	default:
		return 0, fmt.Errorf(
			"invalid withdrawal credential type: %s (must be 0x00, 0x01, 0x02, or 0xb0)", s)
	}
}

// String is the type as accepted by ParseCredentialType, e.g. "0xb0".
func (t CredentialType) String() string {
	return fmt.Sprintf("0x%02x", byte(t))
}

// NeedsAddress reports whether credentials of this type are built from an execution
// address (AddressCredentials) rather than from a BLS withdrawal key (BLSCredentials).
func (t CredentialType) NeedsAddress() bool {
	switch t {
	case CredentialExecution, CredentialCompounding, CredentialBuilder:
		return true
	default:
		return false
	}
}

// BLSCredentials are the 0x00 withdrawal credentials of a BLS withdrawal key:
// sha256(pubkey) with the first byte replaced by the BLS prefix.
func BLSCredentials(withdrawalPubkey phase0.BLSPubKey) [32]byte {
	credentials := sha256.Sum256(withdrawalPubkey[:])
	credentials[0] = byte(CredentialBLS)

	return credentials
}

// AddressCredentials are the withdrawal credentials of an execution address: the type
// byte, 11 zero bytes and the address. The type must be one that NeedsAddress.
func AddressCredentials(
	t CredentialType,
	address bellatrix.ExecutionAddress,
) ([32]byte, error) {
	var credentials [32]byte

	if !t.NeedsAddress() {
		return credentials, fmt.Errorf(
			"withdrawal credential type %s is not built from an execution address", t)
	}

	credentials[0] = byte(t)
	copy(credentials[addressOffset:], address[:])

	return credentials, nil
}
