// Package erc8519 reads and writes ERC-8519 keystores (version 5): the password-encrypted
// ERC-8517 account seed of a leanXMSS key, next to the public key and derivation path of
// that key.
package erc8519

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"

	"github.com/google/uuid"
	"golang.org/x/crypto/scrypt"
	"golang.org/x/text/unicode/norm"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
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

// ErrInvalidPassword is returned by Open when the checksum of the keystore does not
// match the key derived from the password.
var ErrInvalidPassword = errors.New("invalid password or modified keystore")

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
	Scheme          string       `json:"scheme"`
	ChainID         uint64       `json:"chain_id"`
	Role            erc8517.Role `json:"role"`
	VRFRoot         string       `json:"vrf_root,omitempty"`
	XMSSLogLifetime *uint8       `json:"xmss_log_lifetime,omitempty"`
	VRFLogLifetime  *uint8       `json:"vrf_log_lifetime,omitempty"`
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

	saltHex, ok := kdf.Params[paramSalt].(string)
	if !ok {
		return nil, errors.New("missing KDF salt")
	}

	salt, err := hex.DecodeString(saltHex)
	if err != nil {
		return nil, fmt.Errorf("bad salt: %w", err)
	}

	password = bytes.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return -1
		}
		return r
	}, norm.NFKD.Bytes(password))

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

// Binding is the public material authenticated by a keystore. Builders omit VRFRoot.
type Binding struct {
	ChainID         uint64
	Role            erc8517.Role
	Pubkey          [xmss.PublicKeySize]byte
	VRFRoot         *vrf.Value
	XMSSLogLifetime uint8
	VRFLogLifetime  uint8 // zero for builders, which omit the VRF lifetime
}

func (b Binding) validate() error {
	if b.ChainID == 0 || b.ChainID >= 1<<31 {
		return fmt.Errorf("invalid chain ID %d", b.ChainID)
	}
	if b.XMSSLogLifetime > 32 || b.VRFLogLifetime > 32 {
		return errors.New("invalid log lifetime")
	}
	switch b.Role {
	case erc8517.RoleValidator:
		if b.VRFRoot == nil {
			return errors.New("missing validator VRF root")
		}
	case erc8517.RoleBuilder:
		if b.VRFLogLifetime != 0 {
			return errors.New("unexpected builder VRF lifetime")
		}
		if b.VRFRoot != nil {
			return errors.New("unexpected builder VRF root")
		}
	default:
		return fmt.Errorf("unsupported role %d", uint64(b.Role))
	}
	return nil
}

func (b Binding) checkPath(path string) error {
	if path == "" {
		return nil
	}
	parts := strings.Split(path, "/")
	if len(parts) != 7 || parts[0] != "m" || parts[1] != "5326" || parts[2] != "3600" {
		return errors.New("invalid ERC-8517 account path")
	}
	chain, errChain := strconv.ParseUint(parts[3], 10, 31)
	role, errRole := strconv.ParseUint(parts[4], 10, 31)
	_, errIndex := strconv.ParseUint(parts[5], 10, 31)
	_, errGeneration := strconv.ParseUint(parts[6], 10, 31)
	if errGeneration != nil {
		return errors.New("invalid generation in path")
	}
	if errChain != nil || errRole != nil || errIndex != nil || chain != b.ChainID || role != uint64(b.Role) {
		return errors.New("invalid account index or conflicting network or role in path")
	}
	return nil
}

func (b Binding) checkParameter(accountSeed [32]byte) error {
	seed, err := erc8517.XMSSSeed(accountSeed)
	if err != nil {
		return err
	}
	leaves, err := pq.RangeFromLogLifetime(b.XMSSLogLifetime)
	if err != nil {
		return err
	}
	tree, err := xmss.NewTree(seed, leaves)
	if err != nil {
		return err
	}
	if tree.PublicParameter() != [xmss.NodeSize]byte(b.Pubkey[:xmss.NodeSize]) {
		return errors.New("leanXMSS public parameter does not match the seed")
	}
	return nil
}

func (b Binding) checksum(dk, iv, cipherMessage []byte) string {
	h := sha256.New()
	h.Write(dk[cipherKeyBytes:derivedKeyBytes])
	h.Write(iv)
	h.Write(cipherMessage)
	h.Write(b.Pubkey[:])
	if b.VRFRoot != nil {
		h.Write(b.VRFRoot[:])
	}
	context := binary.BigEndian.AppendUint32(nil, uint32(b.ChainID))
	context = binary.BigEndian.AppendUint32(context, uint32(b.Role))
	context = binary.BigEndian.AppendUint32(context, uint32(b.XMSSLogLifetime))
	if b.Role == erc8517.RoleValidator {
		context = binary.BigEndian.AppendUint32(context, uint32(b.VRFLogLifetime))
	}
	h.Write(context)
	return hex.EncodeToString(h.Sum(nil))
}

// Encrypt builds a keystore from explicit parameters, so that the result is deterministic.
// The KDF module is scrypt or PBKDF2 with a derived key length of 64 bytes, the IV is 16
// bytes. Use New for a keystore with a random salt, IV and UUID.
func Encrypt(
	accountSeed [32]byte, password []byte, kdf Module, iv []byte,
	binding Binding, path string, id uuid.UUID, description string,
) (*Keystore, error) {
	if len(iv) != aes.BlockSize {
		return nil, fmt.Errorf("iv must be %d bytes", aes.BlockSize)
	}

	if err := binding.validate(); err != nil {
		return nil, err
	}
	if err := binding.checkPath(path); err != nil {
		return nil, err
	}
	if err := binding.checkParameter(accountSeed); err != nil {
		return nil, err
	}
	dk, err := decryptionKey(password, &kdf)
	if err != nil {
		return nil, err
	}

	cipherMessage, err := aes256CTR(dk[:cipherKeyBytes], iv, accountSeed[:])
	if err != nil {
		return nil, err
	}

	var root string
	if binding.VRFRoot != nil {
		root = hex.EncodeToString(binding.VRFRoot[:])
	}
	ks := &Keystore{
		Crypto: Crypto{
			KDF: kdf,
			Checksum: Module{
				Function: checksumFunction,
				Params:   map[string]any{},
				Message:  binding.checksum(dk, iv, cipherMessage),
			},
			Cipher: Module{
				Function: Cipher,
				Params:   map[string]any{paramIV: hex.EncodeToString(iv)},
				Message:  hex.EncodeToString(cipherMessage),
			},
		},
		Description: description,
		Scheme:      Scheme,
		ChainID:     binding.ChainID,
		Role:        binding.Role,
		VRFRoot:     root,
		Pubkey:      hex.EncodeToString(binding.Pubkey[:]),
		Path:        path,
		UUID:        id.String(),
		Version:     Version,
	}
	if binding.XMSSLogLifetime != 32 {
		ks.XMSSLogLifetime = &binding.XMSSLogLifetime
	}
	if binding.Role == erc8517.RoleValidator && binding.VRFLogLifetime != 32 {
		ks.VRFLogLifetime = &binding.VRFLogLifetime
	}
	return ks, nil
}

// New encrypts an account seed with a random salt, a random IV and a random UUID, using
// PBKDF2. The description is "0x" followed by the public key.
func New(
	accountSeed [32]byte, password string, binding Binding, path string,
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

	return Encrypt(accountSeed, []byte(password), PBKDF2(salt[:]), iv[:], binding, path, id,
		"0x"+hex.EncodeToString(binding.Pubkey[:]))
}

// parseLogLifetime compares the exact JSON number with the integers 0..32.
// A float64 would round 31.9999999999999999 to the default lifetime.
func parseLogLifetime(raw json.RawMessage) (uint8, error) {
	if raw == nil {
		return 32, nil
	}
	invalid := errors.New("expected an integer from 0 through 32")
	number := string(raw)
	if len(number) == 0 || (number[0] != '-' && (number[0] < '0' || number[0] > '9')) {
		return 0, invalid
	}
	mantissa, exp, hasExp := strings.Cut(strings.ToLower(number), "e")
	whole, fraction, _ := strings.Cut(strings.TrimPrefix(mantissa, "-"), ".")
	digits := strings.TrimLeft(whole+fraction, "0")
	// Zero is valid with either sign and any exponent.
	if digits == "" {
		return 0, nil
	}
	significant := strings.TrimRight(digits, "0")
	if mantissa[0] == '-' || len(significant) > 2 {
		return 0, invalid
	}
	var exponent int64
	if hasExp {
		var err error
		exponent, err = strconv.ParseInt(exp, 10, 64)
		if err != nil {
			return 0, invalid
		}
	}
	// Account for the decimal point and the zeros already removed. At most
	// one more zero can fit in a nonzero integer below 33.
	unitExponent := int64(len(fraction) - (len(digits) - len(significant)))
	value, _ := strconv.Atoi(significant)
	switch exponent {
	case unitExponent:
	case unitExponent + 1:
		value *= 10
	default:
		return 0, invalid
	}
	if value > 32 {
		return 0, invalid
	}
	return uint8(value), nil
}

// Open verifies the password, expected chain and role, path, effective lifetimes and seed-derived public
// parameter before returning the seed and the authenticated registration fields.
func Open(data, password []byte, chainID uint64, role erc8517.Role, allowDevnetPruning bool) (Opened, error) {
	// Distinguish missing or null required fields from valid zero/empty values.
	var wire struct {
		Keystore
		Role         *erc8517.Role   `json:"role"`
		Path         *string         `json:"path"`
		Root         json.RawMessage `json:"vrf_root"`
		XMSSLifetime json.RawMessage `json:"xmss_log_lifetime"`
		VRFLifetime  json.RawMessage `json:"vrf_log_lifetime"`
	}
	if err := json.Unmarshal(data, &wire); err != nil {
		return Opened{}, fmt.Errorf("failed to decode the keystore: %w", err)
	}
	ks := &wire.Keystore
	if ks.Version != Version {
		return Opened{}, fmt.Errorf("unsupported keystore version %d", ks.Version)
	}
	if ks.Scheme != Scheme {
		return Opened{}, fmt.Errorf("unknown scheme %q", ks.Scheme)
	}
	if ks.Crypto.Cipher.Function != Cipher {
		return Opened{}, fmt.Errorf("unsupported cipher %q", ks.Crypto.Cipher.Function)
	}
	if ks.Crypto.Checksum.Function != checksumFunction {
		return Opened{}, fmt.Errorf("unsupported checksum %q", ks.Crypto.Checksum.Function)
	}
	if wire.Role == nil || wire.Path == nil {
		return Opened{}, errors.New("keystore requires role and path")
	}
	if _, err := uuid.Parse(ks.UUID); err != nil {
		return Opened{}, errors.New("bad keystore UUID")
	}
	binding := Binding{ChainID: ks.ChainID, Role: *wire.Role}
	pubkey, err := hex.DecodeString(ks.Pubkey)
	if err != nil || len(pubkey) != xmss.PublicKeySize || ks.Pubkey != strings.ToLower(ks.Pubkey) {
		return Opened{}, errors.New("bad public key")
	}
	binding.Pubkey = [xmss.PublicKeySize]byte(pubkey)
	if wire.Root != nil {
		if binding.Role == erc8517.RoleBuilder {
			return Opened{}, errors.New("unexpected builder VRF root")
		}
		var encoded string
		if err := json.Unmarshal(wire.Root, &encoded); err != nil {
			return Opened{}, errors.New("bad VRF root")
		}
		root, err := hex.DecodeString(encoded)
		if err != nil || len(root) != vrf.ValueSize || encoded != strings.ToLower(encoded) {
			return Opened{}, errors.New("bad VRF root")
		}
		binding.VRFRoot = (*vrf.Value)(root)
	}
	binding.XMSSLogLifetime, err = parseLogLifetime(wire.XMSSLifetime)
	if err != nil {
		return Opened{}, fmt.Errorf("xmss_log_lifetime: %w", err)
	}
	if binding.Role == erc8517.RoleValidator {
		binding.VRFLogLifetime, err = parseLogLifetime(wire.VRFLifetime)
		if err != nil {
			return Opened{}, fmt.Errorf("vrf_log_lifetime: %w", err)
		}
	} else if wire.VRFLifetime != nil {
		return Opened{}, errors.New("unexpected builder VRF lifetime")
	}
	if err := binding.validate(); err != nil {
		return Opened{}, err
	}
	ivHex, _ := ks.Crypto.Cipher.Params[paramIV].(string)
	iv, err := hex.DecodeString(ivHex)
	if err != nil || len(iv) != aes.BlockSize {
		return Opened{}, errors.New("bad iv")
	}
	cipherMessage, err := hex.DecodeString(ks.Crypto.Cipher.Message)
	if err != nil || len(cipherMessage) != seedBytes {
		return Opened{}, errors.New("bad cipher message")
	}
	dk, err := decryptionKey(password, &ks.Crypto.KDF)
	if err != nil {
		return Opened{}, err
	}
	want := binding.checksum(dk, iv, cipherMessage)
	if subtle.ConstantTimeCompare([]byte(want), []byte(ks.Crypto.Checksum.Message)) != 1 {
		return Opened{}, ErrInvalidPassword
	}
	if binding.ChainID != chainID || binding.Role != role {
		return Opened{}, errors.New("unexpected network or role")
	}
	if err := binding.checkPath(*wire.Path); err != nil {
		return Opened{}, err
	}
	if !allowDevnetPruning && (binding.XMSSLogLifetime != 32 || (role == erc8517.RoleValidator && binding.VRFLogLifetime != 32)) {
		return Opened{}, errors.New("devnet pruning is disabled for this pruned ERC-8519 key (enable --devnet-pruning or supply a matching log lifetime below 32)")
	}
	secret, err := aes256CTR(dk[:cipherKeyBytes], iv, cipherMessage)
	if err != nil {
		return Opened{}, err
	}
	seed := [32]byte(secret)
	if err := binding.checkParameter(seed); err != nil {
		return Opened{}, err
	}
	return Opened{AccountSeed: seed, Binding: binding}, nil
}

// Opened is the verified keystore material used to check a registration.
type Opened struct {
	AccountSeed [32]byte
	Binding
}
