// Package erc8517 derives the post-quantum seeds of ERC-8517: a hardened-only HD tree
// rooted in a BIP-39 seed, whose leaves are 32-byte account seeds, and the leanXMSS and VRF
// seeds expanded from an account seed.
package erc8517

import (
	"crypto/hkdf"
	"crypto/hmac"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/binary"
	"fmt"
)

const (
	masterKeyDomain = "Ethereum PQ seed"
	purpose         = 5326
	coinType        = 3600
	hardenedOffset  = uint64(1) << 31
	minSeedLen      = 16
	maxSeedLen      = 64
	xmssSeedInfo    = "leanXMSS key"
	vrfSeedInfo     = "VRF key"

	roleValidatorName = "validator"
	roleBuilderName   = "builder"
)

// Role is the role level of an ERC-8517 account path.
type Role uint64

const (
	// RoleValidator is the role of validator accounts. They have a leanXMSS and a VRF seed.
	RoleValidator Role = 0
	// RoleBuilder is the role of builder accounts. They have a leanXMSS seed only.
	RoleBuilder Role = 1
)

// ParseRole returns the role named s, which is "validator" or "builder".
func ParseRole(s string) (Role, error) {
	switch s {
	case roleValidatorName:
		return RoleValidator, nil
	case roleBuilderName:
		return RoleBuilder, nil
	default:
		return 0, fmt.Errorf("unknown role %q, expected validator or builder", s)
	}
}

// String returns the name ParseRole accepts for r, or "role(<n>)" for a role that
// ERC-8517 does not define.
func (r Role) String() string {
	switch r {
	case RoleValidator:
		return roleValidatorName
	case RoleBuilder:
		return roleBuilderName
	default:
		return fmt.Sprintf("role(%d)", uint64(r))
	}
}

// node is one node of the derivation tree: a key and the chain code its children are
// derived with.
type node struct {
	key       [32]byte
	chainCode [32]byte
}

func nodeFromHMAC(key, data []byte) node {
	h := hmac.New(sha512.New, key)
	h.Write(data)
	i := h.Sum(nil)

	var out node

	copy(out.key[:], i[:32])
	copy(out.chainCode[:], i[32:])

	return out
}

// masterNode is the root of the tree for a BIP-39 seed of 16 to 64 bytes.
func masterNode(seed []byte) (node, error) {
	if len(seed) < minSeedLen || len(seed) > maxSeedLen {
		return node{}, fmt.Errorf("seed must be 16 to 64 bytes, got %d", len(seed))
	}

	return nodeFromHMAC([]byte(masterKeyDomain), seed), nil
}

// child is the hardened child of n at index, which is given without the hardened offset.
func (n node) child(index uint64) (node, error) {
	if index >= hardenedOffset {
		return node{}, fmt.Errorf("index %d out of range [0, %d)", index, hardenedOffset)
	}

	data := make([]byte, 0, 1+len(n.key)+4)
	data = append(data, 0x00)
	data = append(data, n.key[:]...)
	data = binary.BigEndian.AppendUint32(data, uint32(index+hardenedOffset))

	return nodeFromHMAC(n.chainCode[:], data), nil
}

// ValidateGeneration checks the hardened child index before starting a CLI operation.
func ValidateGeneration(generation uint64) error {
	if generation >= hardenedOffset {
		return fmt.Errorf("generation %d out of range [0, %d)", generation, hardenedOffset)
	}
	return nil
}

// AccountPath is the derivation path of an account: m/5326/3600/<chain>/<role>/<account>/<generation>.
// Every level is hardened.
func AccountPath(chainID uint64, role Role, account, generation uint64) string {
	return fmt.Sprintf("m/%d/%d/%d/%d/%d/%d", purpose, coinType, chainID, uint64(role), account, generation)
}

// AccountSeed derives the 32-byte seed of an account from a BIP-39 seed. The chain ID must
// be in [1, 2^31), the account and generation in [0, 2^31), and the role one of the defined roles.
func AccountSeed(seed []byte, chainID uint64, role Role, account, generation uint64) ([32]byte, error) {
	if chainID < 1 || chainID >= hardenedOffset {
		return [32]byte{}, fmt.Errorf("chain ID %d out of range [1, %d)", chainID, hardenedOffset)
	}

	if role != RoleValidator && role != RoleBuilder {
		return [32]byte{}, fmt.Errorf("unsupported role %d", uint64(role))
	}

	if err := ValidateGeneration(generation); err != nil {
		return [32]byte{}, err
	}
	n, err := masterNode(seed)
	if err != nil {
		return [32]byte{}, err
	}

	for _, index := range [...]uint64{purpose, coinType, chainID, uint64(role), account, generation} {
		n, err = n.child(index)
		if err != nil {
			return [32]byte{}, err
		}
	}

	return n.key, nil
}

func expandSeed(accountSeed [32]byte, info string) ([32]byte, error) {
	var out [32]byte

	b, err := hkdf.Expand(sha256.New, accountSeed[:], info, len(out))
	if err != nil {
		return out, err
	}

	copy(out[:], b)

	return out, nil
}

// XMSSSeed is the leanXMSS key seed of an account: HKDF-Expand with SHA-256 and the info
// string "leanXMSS key".
func XMSSSeed(accountSeed [32]byte) ([32]byte, error) {
	return expandSeed(accountSeed, xmssSeedInfo)
}

// VRFSeed is the VRF key seed of an account: HKDF-Expand with SHA-256 and the info string
// "VRF key".
func VRFSeed(accountSeed [32]byte) ([32]byte, error) {
	return expandSeed(accountSeed, vrfSeedInfo)
}

// Seeds are all seeds of one account; VRF is nil for builders.
type Seeds struct {
	Path    string
	Account [32]byte
	XMSS    [32]byte
	VRF     *[32]byte
}

// Derive derives the account seed of an account and the leanXMSS and VRF seeds that follow
// from it. Only validators get a VRF seed.
func Derive(seed []byte, chainID uint64, role Role, account, generation uint64) (Seeds, error) {
	path := AccountPath(chainID, role, account, generation)

	accountSeed, err := AccountSeed(seed, chainID, role, account, generation)
	if err != nil {
		return Seeds{}, fmt.Errorf("failed to derive account seed for path %q: %w", path, err)
	}

	xmssSeed, err := XMSSSeed(accountSeed)
	if err != nil {
		return Seeds{}, fmt.Errorf("failed to derive leanXMSS seed for path %q: %w", path, err)
	}

	seeds := Seeds{Path: path, Account: accountSeed, XMSS: xmssSeed}

	if role == RoleValidator {
		vrfSeed, err := VRFSeed(accountSeed)
		if err != nil {
			return Seeds{}, fmt.Errorf("failed to derive VRF seed for path %q: %w", path, err)
		}

		seeds.VRF = &vrfSeed
	}

	return seeds, nil
}
