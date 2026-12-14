// Package registration builds the requests of EIP-8483, with which a validator or a
// builder registers post-quantum material at the registration contracts: the request
// data, and the leanXMSS proof of possession the contracts check.
package registration

import (
	"encoding/binary"
	"fmt"

	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// BLSPubkeySize is the length in bytes of the BLS public key a request names.
	BLSPubkeySize = 48
	// VRFDataSize is the length in bytes of the VRF data of a validator request: the
	// root of its VRF key.
	VRFDataSize = 36
	// ProofLeaf is the leaf the proof of possession is signed at: the contracts accept
	// no other.
	ProofLeaf = 0

	popDomainString = "leanXMSS registration proof of possession v1"
	chainIDBytes    = 32
	hashBytes       = 32
)

// PopDomain is keccak256("leanXMSS registration proof of possession v1"), the domain of
// the message a proof of possession signs.
func PopDomain() [32]byte {
	return keccak256([]byte(popDomainString))
}

// Message is the message of the proof of possession that binds a leanXMSS public key to a
// BLS public key on a chain:
//
//	keccak256(PopDomain | uint256(chain_id) | bls_pubkey | xmss_pubkey) | 0x00000000
func Message(
	chainID uint64, blsPubkey [BLSPubkeySize]byte, xmssPubkey [xmss.PublicKeySize]byte,
) [xmss.MessageSize]byte {
	domain := PopDomain()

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
	// PQData is the post-quantum material: the leanXMSS public key, followed for a
	// validator by its VRF data.
	PQData []byte
	// Signature is the proof of possession.
	Signature [xmss.SignatureSize]byte
}

// Calldata is the input of the call to the registration contract that adds the request:
// bls_pubkey | pq_data | signature.
func (r *Request) Calldata() []byte {
	out := make([]byte, 0, BLSPubkeySize+len(r.PQData)+xmss.SignatureSize)
	out = append(out, r.BLSPubkey[:]...)
	out = append(out, r.PQData...)
	out = append(out, r.Signature[:]...)

	return out
}

// New signs the proof of possession with a leanXMSS key, whose leaves contain ProofLeaf,
// and builds the request. vrfData, VRFDataSize bytes, follows the public key in the
// material of a validator, and is nil for a builder. The proof is verified before it is
// returned.
func New(
	chainID uint64, blsPubkey [BLSPubkeySize]byte, key *xmss.SecretKey, vrfData []byte,
) (*Request, error) {
	if leaves := key.Leaves(); !leaves.Contains(ProofLeaf) {
		return nil, fmt.Errorf(
			"the proof of possession is signed at leaf %d, which is not in the leaves %s of the key",
			ProofLeaf, leaves)
	}

	if vrfData != nil && len(vrfData) != VRFDataSize {
		return nil, fmt.Errorf("VRF data of %d bytes, want %d", len(vrfData), VRFDataSize)
	}

	pubkey, err := key.PublicKey()
	if err != nil {
		return nil, err
	}

	message := Message(chainID, blsPubkey, pubkey)

	signature, err := key.Sign(message, ProofLeaf)
	if err != nil {
		return nil, err
	}

	if err := xmss.Verify(pubkey, message, signature); err != nil {
		return nil, fmt.Errorf("the proof of possession does not verify: %w", err)
	}

	pqData := make([]byte, 0, xmss.PublicKeySize+len(vrfData))
	pqData = append(pqData, pubkey[:]...)
	pqData = append(pqData, vrfData...)

	return &Request{BLSPubkey: blsPubkey, PQData: pqData, Signature: signature}, nil
}

func keccak256(data []byte) [32]byte {
	var out [32]byte

	h := sha3.NewLegacyKeccak256()
	// hash.Hash: Write never returns an error.
	_, _ = h.Write(data)
	h.Sum(out[:0])

	return out
}
