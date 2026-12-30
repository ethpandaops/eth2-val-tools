// Package signing computes the domains and signing roots of the consensus spec on
// go-eth2-client types, with hash tree roots from dynamic-ssz.
package signing

import (
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	dynssz "github.com/pk910/dynamic-ssz"
)

// Domain types of the consensus spec used by this tool.
var (
	// DomainDeposit is DOMAIN_DEPOSIT.
	DomainDeposit = phase0.DomainType{0x03, 0x00, 0x00, 0x00}
	// DomainBLSToExecutionChange is DOMAIN_BLS_TO_EXECUTION_CHANGE.
	DomainBLSToExecutionChange = phase0.DomainType{0x0a, 0x00, 0x00, 0x00}
	// DomainBuilderDeposit is DOMAIN_BUILDER_DEPOSIT of ePBS (EIP-7732).
	DomainBuilderDeposit = phase0.DomainType{0x0e, 0x00, 0x00, 0x00}
)

// domainTypeLength is the number of leading domain bytes taken by the domain type; the
// rest of the domain is the start of the fork data root.
const domainTypeLength = 4

// ssz hashes every container. The containers used here do not depend on preset values,
// so one instance without a spec serves all calls. It is safe for concurrent use.
var ssz = dynssz.NewDynSsz(nil)

// HashTreeRoot is the SSZ hash tree root of a consensus container, computed with
// dynamic-ssz. The containers used here do not depend on preset values, so one
// package-level dynssz.NewDynSsz(nil) instance serves all calls.
func HashTreeRoot(v any) (phase0.Root, error) {
	root, err := ssz.HashTreeRoot(v)
	if err != nil {
		return phase0.Root{}, fmt.Errorf("failed to compute hash tree root of %T: %w", v, err)
	}

	return phase0.Root(root), nil
}

// ComputeDomain is compute_domain of the consensus spec:
// domain type | hash_tree_root(ForkData{forkVersion, genesisValidatorsRoot})[:28].
func ComputeDomain(
	domainType phase0.DomainType,
	forkVersion phase0.Version,
	genesisValidatorsRoot phase0.Root,
) (phase0.Domain, error) {
	forkDataRoot, err := HashTreeRoot(&phase0.ForkData{
		CurrentVersion:        forkVersion,
		GenesisValidatorsRoot: genesisValidatorsRoot,
	})
	if err != nil {
		return phase0.Domain{}, fmt.Errorf("failed to compute fork data root: %w", err)
	}

	var domain phase0.Domain

	copy(domain[:domainTypeLength], domainType[:])
	copy(domain[domainTypeLength:], forkDataRoot[:])

	return domain, nil
}

// SigningRoot is compute_signing_root: hash_tree_root(SigningData{objectRoot, domain}).
func SigningRoot(objectRoot phase0.Root, domain phase0.Domain) (phase0.Root, error) {
	root, err := HashTreeRoot(&phase0.SigningData{
		ObjectRoot: objectRoot,
		Domain:     domain,
	})
	if err != nil {
		return phase0.Root{}, fmt.Errorf("failed to compute signing root: %w", err)
	}

	return root, nil
}
