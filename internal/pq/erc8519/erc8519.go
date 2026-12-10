// Package erc8519 reads and writes ERC-8519 keystores (version 5): the password-encrypted
// ERC-8517 account seed of a leanXMSS key, next to the public key and derivation path of
// that key.
package erc8519

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/google/uuid"
	"golang.org/x/crypto/scrypt"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// Version is the keystore version of ERC-8519.
	Version = 5
	// Scheme is the signature scheme of the keys this package stores.
	Scheme = "leanxmss"
	// Cipher is the only cipher function of ERC-8519 keystores.
	Cipher = "aes-256-ctr"
)

const (
	// derivedKeyBytes is the length of the key the KDF derives from the password: 32
	// bytes of cipher key followed by 32 bytes of checksum key.
	derivedKeyBytes = 64
	// cipherKeyBytes is the length of the AES-256 key at the start of the derived key.
	cipherKeyBytes = 32
	// seedBytes is the length of the encrypted account seed.
	seedBytes = 32
	// saltBytes is the length of the random salt of a new keystore.
	saltBytes = 32
	// pbkdf2Iterations is the PBKDF2 iteration count of a new keystore.
	pbkdf2Iterations = 262144

	kdfScrypt        = "scrypt"
	kdfPBKDF2        = "pbkdf2"
	prfHMACSHA256    = "hmac-sha256"
	checksumFunction = "sha256"

	paramDKLen = "dklen"
	paramSalt  = "salt"
	paramPRF   = "prf"
	paramIV    = "iv"
)

// ErrInvalidPassword is returned by Decrypt when the checksum of the keystore does not
// match the key derived from the password.
var ErrInvalidPassword = errors.New("invalid password")

// Module is one of the three crypto modules of a keystore: a function, its parameters and
// the message it produced.
type Module struct {
	Function string         `json:"function"`
	Params   map[string]any `json:"params"`
	Message  string         `json:"message"`
}

// Crypto holds the modules that protect the account seed: the key derivation function, the
// password checksum and the cipher.
type Crypto struct {
	KDF      Module `json:"kdf"`
	Checksum Module `json:"checksum"`
	Cipher   Module `json:"cipher"`
}

// Keystore is an ERC-8519 keystore. Its JSON encoding is the keystore file.
type Keystore struct {
	Crypto Crypto `json:"crypto"`
	// Description is free text; New sets it to "0x" followed by the public key.
	Description string `json:"description"`
	// Scheme is the signature scheme of the key, see Scheme.
	Scheme string `json:"scheme"`
	// Pubkey is the leanXMSS public key as hex without the 0x prefix.
	Pubkey string `json:"pubkey"`
	// Path is the ERC-8517 derivation path of the account seed.
	Path string `json:"path"`
	// UUID identifies the keystore.
	UUID string `json:"uuid"`
	// Version is the keystore version, see Version.
	Version int `json:"version"`
}

// PBKDF2 returns the KDF module of a new keystore: PBKDF2 with HMAC-SHA-256, 262144
// iterations and a 64-byte derived key, on the given salt.
func PBKDF2(salt []byte) Module {
	return Module{
		Function: kdfPBKDF2,
		Params: map[string]any{
			paramDKLen: derivedKeyBytes,
			"c":        pbkdf2Iterations,
			paramPRF:   prfHMACSHA256,
			paramSalt:  hex.EncodeToString(salt),
		},
		Message: "",
	}
}

// paramInt reads an integer parameter of a KDF module. Parameters are ints when the module
// was built in Go and float64 when it was decoded from JSON.
func paramInt(params map[string]any, name string) (int, error) {
	switch v := params[name].(type) {
	case int:
		return v, nil
	case float64:
		if v != math.Trunc(v) || v < math.MinInt32 || v > math.MaxInt32 {
			return 0, fmt.Errorf("kdf param %q is not an integer", name)
		}

		return int(v), nil
	default:
		return 0, fmt.Errorf("kdf param %q is missing", name)
	}
}

// decryptionKey derives the 64-byte decryption key from the password with the KDF module of
// a keystore, which is scrypt or PBKDF2 with HMAC-SHA-256.
func decryptionKey(password []byte, kdf *Module) ([]byte, error) {
	dklen, err := paramInt(kdf.Params, paramDKLen)
	if err != nil {
		return nil, err
	}

	if dklen != derivedKeyBytes {
		return nil, fmt.Errorf("dklen must be %d, got %d", derivedKeyBytes, dklen)
	}

	saltHex, _ := kdf.Params[paramSalt].(string)

	salt, err := hex.DecodeString(saltHex)
	if err != nil {
		return nil, fmt.Errorf("bad salt: %w", err)
	}

	switch kdf.Function {
	case kdfScrypt:
		n, err := paramInt(kdf.Params, "n")
		if err != nil {
			return nil, err
		}

		r, err := paramInt(kdf.Params, "r")
		if err != nil {
			return nil, err
		}

		p, err := paramInt(kdf.Params, "p")
		if err != nil {
			return nil, err
		}

		dk, err := scrypt.Key(password, salt, n, r, p, derivedKeyBytes)
		if err != nil {
			return nil, fmt.Errorf("failed to derive the decryption key with scrypt: %w", err)
		}

		return dk, nil
	case kdfPBKDF2:
		c, err := paramInt(kdf.Params, "c")
		if err != nil {
			return nil, err
		}

		if prf, _ := kdf.Params[paramPRF].(string); prf != prfHMACSHA256 {
			return nil, fmt.Errorf("unsupported prf %q", prf)
		}

		dk, err := pbkdf2.Key(sha256.New, string(password), salt, c, derivedKeyBytes)
		if err != nil {
			return nil, fmt.Errorf("failed to derive the decryption key with pbkdf2: %w", err)
		}

		return dk, nil
	default:
		return nil, fmt.Errorf("unsupported kdf %q", kdf.Function)
	}
}

// aes256CTR runs AES-256 in counter mode over in. Encryption and decryption are the same
// operation.
func aes256CTR(key, iv, in []byte) ([]byte, error) {
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, fmt.Errorf("failed to set up aes: %w", err)
	}

	out := make([]byte, len(in))
	cipher.NewCTR(block, iv).XORKeyStream(out, in)

	return out, nil
}

// checksum is the password checksum of a keystore as hex: sha256 of the second half of the
// decryption key followed by the cipher message.
func checksum(decryptionKey, cipherMessage []byte) string {
	h := sha256.New()
	h.Write(decryptionKey[cipherKeyBytes:derivedKeyBytes])
	h.Write(cipherMessage)

	return hex.EncodeToString(h.Sum(nil))
}

// Encrypt builds a keystore from explicit parameters, so that the result is deterministic.
// The KDF module is scrypt or PBKDF2 with a derived key length of 64 bytes, the IV is 16
// bytes. Use New for a keystore with a random salt, IV and UUID.
func Encrypt(
	accountSeed [32]byte, password []byte, kdf Module, iv []byte,
	pubkey [xmss.PublicKeySize]byte, path string, id uuid.UUID, description string,
) (*Keystore, error) {
	if len(iv) != aes.BlockSize {
		return nil, fmt.Errorf("iv must be %d bytes", aes.BlockSize)
	}

	dk, err := decryptionKey(password, &kdf)
	if err != nil {
		return nil, err
	}

	cipherMessage, err := aes256CTR(dk[:cipherKeyBytes], iv, accountSeed[:])
	if err != nil {
		return nil, err
	}

	return &Keystore{
		Crypto: Crypto{
			KDF: kdf,
			Checksum: Module{
				Function: checksumFunction,
				Params:   map[string]any{},
				Message:  checksum(dk, cipherMessage),
			},
			Cipher: Module{
				Function: Cipher,
				Params:   map[string]any{paramIV: hex.EncodeToString(iv)},
				Message:  hex.EncodeToString(cipherMessage),
			},
		},
		Description: description,
		Scheme:      Scheme,
		Pubkey:      hex.EncodeToString(pubkey[:]),
		Path:        path,
		UUID:        id.String(),
		Version:     Version,
	}, nil
}

// New encrypts an account seed with a random salt, a random IV and a random UUID, using
// PBKDF2. The description is "0x" followed by the public key.
func New(
	accountSeed [32]byte, password string, pubkey [xmss.PublicKeySize]byte, path string,
) (*Keystore, error) {
	var salt [saltBytes]byte

	if _, err := rand.Read(salt[:]); err != nil {
		return nil, fmt.Errorf("failed to read random bytes for the salt: %w", err)
	}

	var iv [aes.BlockSize]byte

	if _, err := rand.Read(iv[:]); err != nil {
		return nil, fmt.Errorf("failed to read random bytes for the iv: %w", err)
	}

	id, err := uuid.NewRandom()
	if err != nil {
		return nil, fmt.Errorf("failed to create the keystore uuid: %w", err)
	}

	return Encrypt(accountSeed, []byte(password), PBKDF2(salt[:]), iv[:], pubkey, path, id,
		"0x"+hex.EncodeToString(pubkey[:]))
}

// Decrypt returns the account seed of a keystore file. It fails with ErrInvalidPassword
// when the password does not match the checksum.
//
// A keystore does not record the range of leaves its key was built over, and the public
// key of a seed depends on it: leaves is that range. In a build with leanXMSS support,
// Decrypt also derives the public key of the seed over leaves and refuses the keystore
// when it is not the keystore's public key, which builds the key: hours for the full
// range. A build without it (xmss.Supported == false) skips that check.
func Decrypt(data []byte, password []byte, leaves pq.Range) ([32]byte, error) {
	var (
		accountSeed [32]byte
		ks          Keystore
	)

	if err := json.Unmarshal(data, &ks); err != nil {
		return accountSeed, fmt.Errorf("failed to decode the keystore: %w", err)
	}

	if ks.Version != Version {
		return accountSeed, fmt.Errorf("unsupported keystore version %d", ks.Version)
	}

	if ks.Scheme != Scheme {
		return accountSeed, fmt.Errorf("unknown scheme %q", ks.Scheme)
	}

	if ks.Crypto.Cipher.Function != Cipher {
		return accountSeed, fmt.Errorf("unsupported cipher %q", ks.Crypto.Cipher.Function)
	}

	dk, err := decryptionKey(password, &ks.Crypto.KDF)
	if err != nil {
		return accountSeed, err
	}

	cipherMessage, err := hex.DecodeString(ks.Crypto.Cipher.Message)
	if err != nil || len(cipherMessage) != seedBytes {
		return accountSeed, errors.New("bad cipher message")
	}

	want := checksum(dk, cipherMessage)
	if subtle.ConstantTimeCompare([]byte(want), []byte(ks.Crypto.Checksum.Message)) != 1 {
		return accountSeed, ErrInvalidPassword
	}

	ivHex, _ := ks.Crypto.Cipher.Params[paramIV].(string)

	iv, err := hex.DecodeString(ivHex)
	if err != nil || len(iv) != aes.BlockSize {
		return accountSeed, errors.New("bad iv")
	}

	secret, err := aes256CTR(dk[:cipherKeyBytes], iv, cipherMessage)
	if err != nil {
		return accountSeed, err
	}

	copy(accountSeed[:], secret)

	if !xmss.Supported {
		return accountSeed, nil
	}

	if err := checkPubkey(accountSeed, leaves, ks.Pubkey); err != nil {
		return [32]byte{}, err
	}

	return accountSeed, nil
}

// checkPubkey derives the leanXMSS public key of an account seed over a range of leaves
// and compares it with the public key a keystore names.
func checkPubkey(accountSeed [32]byte, leaves pq.Range, pubkeyHex string) error {
	xmssSeed, err := erc8517.XMSSSeed(accountSeed)
	if err != nil {
		return fmt.Errorf("failed to derive the leanXMSS seed: %w", err)
	}

	pubkey, err := xmss.PublicKey(xmssSeed, leaves)
	if err != nil {
		return fmt.Errorf("failed to derive the leanXMSS public key: %w", err)
	}

	if !strings.EqualFold(hex.EncodeToString(pubkey[:]), pubkeyHex) {
		return fmt.Errorf(
			"the public key of the decrypted seed over the leaves %s is not the keystore's", leaves)
	}

	return nil
}
