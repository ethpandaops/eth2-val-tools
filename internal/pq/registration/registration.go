// Package registration builds the requests of EIP-8483, with which a validator or a
// builder registers post-quantum material at the registration contracts: the request
// data, and the leanXMSS proof of possession the contracts check.
package registration

import (
	"encoding/binary"
	"errors"
	"fmt"

	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// BLSPubkeySize is the length in bytes of the BLS public key a request names.
	BLSPubkeySize = 48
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

// New signs the proof of possession of the leanXMSS key of xmssSeed over leaves, which
// contain ProofLeaf, and builds the request. vrfData follows the public key in the
// material of a validator, and is nil for a builder.
func New(
	chainID uint64, blsPubkey [BLSPubkeySize]byte, xmssSeed [32]byte, leaves xmss.Range,
	vrfData []byte,
) (*Request, error) {
	if !leaves.Contains(ProofLeaf) {
		return nil, fmt.Errorf(
			"the proof of possession is signed at leaf %d, which is not in the leaves %s of the key",
			ProofLeaf, leaves)
	}

	pubkey, err := xmss.PublicKey(xmssSeed, leaves)
	if err != nil {
		return nil, err
	}

	message := Message(chainID, blsPubkey, pubkey)

	signature, err := xmss.Sign(xmssSeed, leaves, message, ProofLeaf)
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

// VRFData is the VRF data of a validator request: the first size bytes of the root of
// the VRF key of vrfSeed over slots. EIP-8483 has 32 bytes of it, a VRF root has
// leanvrf.RootSize.
func VRFData(vrfSeed [32]byte, slots xmss.Range, size int) ([]byte, error) {
	if size < 1 || size > leanvrf.RootSize {
		return nil, fmt.Errorf("invalid VRF data size %d: must be between 1 and %d",
			size, leanvrf.RootSize)
	}

	root, _, err := leanvrf.RootAndCache(vrfSeed, slots)
	if err != nil {
		return nil, err
	}

	if root == [leanvrf.RootSize]byte{} {
		return nil, errors.New("the VRF key has a zero root")
	}

	return root[:size], nil
}

func keccak256(data []byte) [32]byte {
	var out [32]byte

	h := sha3.NewLegacyKeccak256()
	h.Write(data)
	h.Sum(out[:0])

	return out
}
