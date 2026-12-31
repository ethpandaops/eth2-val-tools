// Package registration builds the requests of EIP-8483, with which a validator or a
// builder registers post-quantum material at the registration contracts: the request
// data, and the leanXMSS proof of possession the contracts check.
//
// The calldata is the one the contracts of ethereum/sys-asm#64 (6eedcea1) take:
//
//	validator   bls_pubkey (48) | pq_data (80) | sweep_threshold (2, BE) | proof (2264)
//	builder     bls_pubkey (48) | pq_data (40) | proof (2264)
//	proof       BE32(leaf index) | the leanXMSS signature after its leaf index (2260)
//
// pq_data is the leanXMSS public key (P || root), followed for a validator by the root of
// its VRF key.
package registration

import (
	"encoding/binary"
	"fmt"

	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// BLSPubkeySize is the length in bytes of the BLS public key a request names.
	BLSPubkeySize = 48
	// VRFDataSize is the length in bytes of the VRF data of a validator request: the
	// root of its VRF key.
	VRFDataSize = 40
	// SweepThresholdSize is the length in bytes of the big-endian sweep threshold
	// carried by validator registration requests.
	SweepThresholdSize = 2
	// ProofSize is the length in bytes of the proof of possession in the calldata: the
	// leaf index, 4 big-endian bytes, then the signature without its leaf index.
	ProofSize = xmss.SignatureSize

	leafIndexSize            = 4
	validatorPopDomainString = "leanXMSS validator registration proof of possession v1"
	builderPopDomainString   = "leanXMSS builder registration proof of possession v1"
	chainIDBytes             = 32
	hashBytes                = 32
)

// PopDomain is keccak256 of the domain string of the role, the domain of the message a
// proof of possession signs.
func PopDomain(role erc8517.Role) [32]byte {
	if role == erc8517.RoleBuilder {
		return keccak256([]byte(builderPopDomainString))
	}

	return keccak256([]byte(validatorPopDomainString))
}

// Message is the message of the proof of possession that binds a leanXMSS public key to a
// BLS public key on a chain:
//
//	keccak256(PopDomain | uint256(chain_id) | bls_pubkey | xmss_pubkey) | 0^8
func Message(
	chainID uint64, role erc8517.Role, blsPubkey [BLSPubkeySize]byte,
	xmssPubkey [xmss.PublicKeySize]byte,
) [xmss.MessageSize]byte {
	domain := PopDomain(role)

	var chain [chainIDBytes]byte

	binary.BigEndian.PutUint64(chain[chainIDBytes-8:], chainID)

	preimage := make([]byte, 0, hashBytes+chainIDBytes+BLSPubkeySize+xmss.PublicKeySize)
	preimage = append(preimage, domain[:]...)
	preimage = append(preimage, chain[:]...)
	preimage = append(preimage, blsPubkey[:]...)
	preimage = append(preimage, xmssPubkey[:]...)

	digest := keccak256(preimage)

	var message [xmss.MessageSize]byte

	copy(message[:], digest[:])

	return message
}

// Request is one registration request.
type Request struct {
	// BLSPubkey is the BLS public key of the validator or the builder.
	BLSPubkey [BLSPubkeySize]byte
	// PQData is the post-quantum material: the leanXMSS public key (P || root),
	// followed for a validator by its VRF data.
	PQData []byte
	// SweepThreshold is the big-endian sweep threshold of a validator request
	// (unused for builders).
	SweepThreshold uint16
	// LeafIndex is the leaf the proof of possession is signed at.
	LeafIndex uint32
	// Signature is the proof of possession as leanVM encodes it, which starts with the
	// leaf index, 4 big-endian bytes.
	Signature [xmss.SignatureSize]byte
}

// Proof is the proof of possession as the registration contracts take it: the leaf
// index, 4 big-endian bytes, then the signature without its leaf index.
func (r *Request) Proof() [ProofSize]byte {
	var proof [ProofSize]byte

	binary.BigEndian.PutUint32(proof[:], r.LeafIndex)
	copy(proof[leafIndexSize:], r.Signature[leafIndexSize:])

	return proof
}

// Calldata is the input of the call to the registration contract that adds the request:
// bls_pubkey | pq_data | sweep_threshold (validators only) | proof.
func (r *Request) Calldata() []byte {
	proof := r.Proof()
	hasSweep := len(r.PQData) == xmss.PublicKeySize+VRFDataSize

	extra := 0
	if hasSweep {
		extra = SweepThresholdSize
	}

	out := make([]byte, 0, BLSPubkeySize+len(r.PQData)+extra+ProofSize)
	out = append(out, r.BLSPubkey[:]...)
	out = append(out, r.PQData...)

	if hasSweep {
		out = binary.BigEndian.AppendUint16(out, r.SweepThreshold)
	}

	out = append(out, proof[:]...)

	return out
}

// New signs the proof of possession with a leanXMSS key, at the first leaf of its range,
// and builds the request. vrfData, VRFDataSize bytes, follows the public key in the
// material of a validator, and is nil for a builder. sweepThreshold is encoded in
// validator calldata and ignored for builders. The proof is verified before it is
// returned.
func New(
	chainID uint64, blsPubkey [BLSPubkeySize]byte, key *xmss.SecretKey,
	vrfData []byte, sweepThreshold uint16,
) (*Request, error) {
	leaf := key.Leaves().First

	if vrfData != nil && len(vrfData) != VRFDataSize {
		return nil, fmt.Errorf("VRF data of %d bytes, want %d", len(vrfData), VRFDataSize)
	}

	pubkey, err := key.PublicKey()
	if err != nil {
		return nil, err
	}

	role := erc8517.RoleValidator
	if vrfData == nil {
		role = erc8517.RoleBuilder
		sweepThreshold = 0
	}

	message := Message(chainID, role, blsPubkey, pubkey)

	signature, err := key.Sign(message, leaf)
	if err != nil {
		return nil, err
	}

	if signed := binary.BigEndian.Uint32(signature[:]); signed != leaf {
		return nil, fmt.Errorf("the proof of possession is signed at leaf %d, want %d", signed, leaf)
	}

	if err := xmss.Verify(pubkey, message, signature); err != nil {
		return nil, fmt.Errorf("the proof of possession does not verify: %w", err)
	}

	pqData := make([]byte, 0, xmss.PublicKeySize+len(vrfData))
	pqData = append(pqData, pubkey[:]...)
	pqData = append(pqData, vrfData...)

	return &Request{
		BLSPubkey:      blsPubkey,
		PQData:         pqData,
		SweepThreshold: sweepThreshold,
		LeafIndex:      leaf,
		Signature:      signature,
	}, nil
}

func keccak256(data []byte) [32]byte {
	var out [32]byte

	h := sha3.NewLegacyKeccak256()
	// hash.Hash: Write never returns an error.
	_, _ = h.Write(data)
	h.Sum(out[:0])

	return out
}
