package deposit

import (
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/phase0"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/signing"
)

// DefaultAmountGwei is the default deposit amount: MAX_EFFECTIVE_BALANCE of the mainnet
// preset.
const DefaultAmountGwei = uint64(32_000_000_000)

// dataVersion is the "version" field of the output, required by the ethereal CLI.
const dataVersion = 1

// Data is one line of deposit-data output. Field order is alphabetical by JSON key:
// the old tool marshalled a map, and the bytes must not change. Hex fields carry no
// "0x" prefix.
type Data struct {
	// Account is the EIP-2334 path of the validator signing key.
	Account string `json:"account"`
	// DepositDataRoot is the hash tree root of the signed deposit data.
	DepositDataRoot string `json:"deposit_data_root"`
	// Pubkey is the validator public key.
	Pubkey string `json:"pubkey"`
	// Signature is the deposit signature of the validator signing key.
	Signature string `json:"signature"`
	// Value is the deposit amount in Gwei.
	Value uint64 `json:"value"`
	// Version is always 1.
	Version int `json:"version"`
	// WithdrawalCredentials are the 32 bytes of withdrawal credentials.
	WithdrawalCredentials string `json:"withdrawal_credentials"`
}

// DomainType is the domain type a deposit with the given withdrawal credentials is
// signed under: DOMAIN_BUILDER_DEPOSIT for builder credentials, which the consensus spec
// checks in is_valid_builder_deposit_signature, and DOMAIN_DEPOSIT for all others. The
// two domains keep a validator deposit from being replayed as a builder deposit and the
// other way around.
func DomainType(credentials [32]byte) phase0.DomainType {
	if CredentialType(credentials[0]) == CredentialBuilder {
		return signing.DomainBuilderDeposit
	}

	return signing.DomainDeposit
}

// Build signs a deposit of amountGwei for the validator signing key with the given
// withdrawal credentials. The deposit domain is computed from the DomainType of the
// credentials, forkVersion and a zero genesis validators root, as the consensus spec
// defines it for deposits.
func Build(
	key *blskey.Key,
	credentials [32]byte,
	amountGwei uint64,
	forkVersion phase0.Version,
) (*Data, error) {
	if key == nil {
		return nil, errors.New("validator signing key is missing")
	}

	pubkey := phase0.BLSPubKey(key.Pubkey)
	amount := phase0.Gwei(amountGwei)

	messageRoot, err := signing.HashTreeRoot(&phase0.DepositMessage{
		PublicKey:             pubkey,
		WithdrawalCredentials: credentials[:],
		Amount:                amount,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to hash deposit message: %w", err)
	}

	domain, err := signing.ComputeDomain(DomainType(credentials), forkVersion, phase0.Root{})
	if err != nil {
		return nil, fmt.Errorf("failed to compute deposit domain: %w", err)
	}

	signingRoot, err := signing.SigningRoot(messageRoot, domain)
	if err != nil {
		return nil, fmt.Errorf("failed to compute deposit signing root: %w", err)
	}

	signature := phase0.BLSSignature(key.Sign(signingRoot))

	dataRoot, err := signing.HashTreeRoot(&phase0.DepositData{
		PublicKey:             pubkey,
		WithdrawalCredentials: credentials[:],
		Amount:                amount,
		Signature:             signature,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to hash deposit data: %w", err)
	}

	return &Data{
		Account:               key.Path,
		DepositDataRoot:       hex.EncodeToString(dataRoot[:]),
		Pubkey:                hex.EncodeToString(pubkey[:]),
		Signature:             hex.EncodeToString(signature[:]),
		Value:                 amountGwei,
		Version:               dataVersion,
		WithdrawalCredentials: hex.EncodeToString(credentials[:]),
	}, nil
}
