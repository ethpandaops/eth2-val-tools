// Package keystore builds EIP-2335 (keystore v4) entries for BLS12-381 validator keys.
package keystore

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"

	"github.com/google/uuid"
	keystorev4 "github.com/protolambda/go-keystorev4"
)

const (
	// SecureIterations is the PBKDF2 iteration count of a regular keystore.
	SecureIterations = 262144
	// InsecureIterations is the PBKDF2 iteration count of an insecure keystore. It makes
	// encryption and decryption much faster, which is only acceptable for ephemeral testnets.
	InsecureIterations = 2
)

const (
	// passphraseBytes is the amount of random bytes behind a passphrase.
	passphraseBytes = 32
	// saltBytes is the length of the PBKDF2 salt.
	saltBytes = 32
	// derivedKeyBytes is the length of the key PBKDF2 derives from the passphrase.
	derivedKeyBytes = 32
	// pbkdf2PRF is the pseudo-random function PBKDF2 runs on.
	pbkdf2PRF = "hmac-sha256"
	// keystoreVersion is the EIP-2335 keystore version.
	keystoreVersion = 4
)

// Entry is one validator key together with everything needed to store it as an
// EIP-2335 keystore: its identifier, its name and the passphrase that encrypts it.
type Entry struct {
	// ID is the UUID of the keystore.
	ID uuid.UUID
	// Name is "val_" followed by the public key as hex without the 0x prefix.
	Name string
	// Pubkey is the compressed BLS12-381 public key.
	Pubkey [48]byte
	// Secret is the BLS12-381 secret key.
	Secret [32]byte
	// Passphrase encrypts the keystore: 32 random bytes in URL-safe base64, which keeps
	// it printable.
	Passphrase string
	// Insecure selects InsecureIterations instead of SecureIterations.
	Insecure bool
}

// NewEntry creates the entry of a key with a new random passphrase and a new random UUID.
func NewEntry(secret [32]byte, pubkey [48]byte, insecure bool) (*Entry, error) {
	var pass [passphraseBytes]byte

	if _, err := rand.Read(pass[:]); err != nil {
		return nil, fmt.Errorf("failed to read random bytes for the passphrase: %w", err)
	}

	id, err := uuid.NewRandom()
	if err != nil {
		return nil, fmt.Errorf("failed to generate keystore UUID: %w", err)
	}

	return &Entry{
		ID:         id,
		Name:       "val_" + hex.EncodeToString(pubkey[:]),
		Pubkey:     pubkey,
		Secret:     secret,
		Passphrase: base64.URLEncoding.EncodeToString(pass[:]),
		Insecure:   insecure,
	}, nil
}

// Encrypt encrypts the secret key with the passphrase of the entry and returns the
// EIP-2335 keystore as compact JSON: PBKDF2 with a new random salt as key derivation,
// AES-128-CTR with a new random IV as cipher and SHA-256 as checksum. Every call returns
// a different encoding of the same keystore.
func (e *Entry) Encrypt() ([]byte, error) {
	var salt [saltBytes]byte

	if _, err := rand.Read(salt[:]); err != nil {
		return nil, fmt.Errorf("failed to read random bytes for the salt: %w", err)
	}

	kdfParams := &keystorev4.PBKDF2Params{
		Dklen: derivedKeyBytes,
		C:     SecureIterations,
		Prf:   pbkdf2PRF,
		Salt:  salt[:],
	}

	if e.Insecure {
		kdfParams.C = InsecureIterations
	}

	cipherParams, err := keystorev4.NewAES128CTRParams()
	if err != nil {
		return nil, fmt.Errorf("failed to create AES128CTR params: %w", err)
	}

	crypto, err := keystorev4.Encrypt(e.Secret[:], []byte(e.Passphrase),
		kdfParams, keystorev4.Sha256ChecksumParams, cipherParams)
	if err != nil {
		return nil, fmt.Errorf("failed to encrypt secret: %w", err)
	}

	data, err := json.Marshal(&keystorev4.Keystore{
		Crypto:      *crypto,
		Description: e.PubHex(),
		Pubkey:      e.Pubkey[:],
		Path:        "",
		UUID:        e.ID,
		Version:     keystoreVersion,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to encode keystore: %w", err)
	}

	return data, nil
}

// PubHex returns the public key as lowercase hex with the 0x prefix.
func (e *Entry) PubHex() string {
	return "0x" + e.PubHexBare()
}

// PubHexBare returns the public key as lowercase hex without the 0x prefix.
func (e *Entry) PubHexBare() string {
	return hex.EncodeToString(e.Pubkey[:])
}
