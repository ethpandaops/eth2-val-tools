// Package blschange builds signed BLS-to-execution-change messages, which move a
// validator from BLS (0x00) withdrawal credentials to an execution address.
package blschange

import (
	"errors"
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/capella"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/signing"
)

// Build signs the change of validatorIndex's withdrawal credentials from the BLS
// withdrawal key to executionAddress. The result marshals to the beacon API JSON
// form: decimal-string index, 0x hex pubkey and signature, EIP-55 execution address.
func Build(
	withdrawalKey *blskey.Key,
	validatorIndex uint64,
	executionAddress bellatrix.ExecutionAddress,
	forkVersion phase0.Version,
	genesisValidatorsRoot phase0.Root,
) (*capella.SignedBLSToExecutionChange, error) {
	if withdrawalKey == nil {
		return nil, errors.New("withdrawal key is missing")
	}

	message := &capella.BLSToExecutionChange{
		ValidatorIndex:     phase0.ValidatorIndex(validatorIndex),
		FromBLSPubkey:      phase0.BLSPubKey(withdrawalKey.Pubkey),
		ToExecutionAddress: executionAddress,
	}

	messageRoot, err := signing.HashTreeRoot(message)
	if err != nil {
		return nil, fmt.Errorf("failed to hash BLS to execution change: %w", err)
	}

	domain, err := signing.ComputeDomain(
		signing.DomainBLSToExecutionChange, forkVersion, genesisValidatorsRoot)
	if err != nil {
		return nil, fmt.Errorf("failed to compute BLS to execution change domain: %w", err)
	}

	signingRoot, err := signing.SigningRoot(messageRoot, domain)
	if err != nil {
		return nil, fmt.Errorf("failed to compute BLS to execution change signing root: %w",
			err)
	}

	return &capella.SignedBLSToExecutionChange{
		Message:   message,
		Signature: phase0.BLSSignature(withdrawalKey.Sign(signingRoot)),
	}, nil
}
