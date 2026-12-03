package keystore

import (
	"bytes"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/uuid"
	keystorev4 "github.com/protolambda/go-keystorev4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testKey returns a secret and a public key filled with distinct, recognisable bytes.
// The keystore does not check that they belong together, so no BLS derivation is needed.
func testKey(seed byte) (secret [32]byte, pubkey [48]byte) {
	for i := range secret {
		secret[i] = seed + byte(i)
	}

	for i := range pubkey {
		pubkey[i] = seed ^ byte(0xff-i)
	}

	return secret, pubkey
}

func TestNewEntry(t *testing.T) {
	tests := []struct {
		name     string
		seed     byte
		insecure bool
	}{
		{name: "secure", seed: 0x01, insecure: false},
		{name: "insecure", seed: 0x80, insecure: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			secret, pubkey := testKey(tt.seed)

			entry, err := NewEntry(secret, pubkey, tt.insecure)
			require.NoError(t, err)

			assert.Equal(t, secret, entry.Secret)
			assert.Equal(t, pubkey, entry.Pubkey)
			assert.Equal(t, tt.insecure, entry.Insecure)
			assert.Equal(t, "val_"+hex.EncodeToString(pubkey[:]), entry.Name)

			assert.NotEqual(t, uuid.Nil, entry.ID)
			assert.Equal(t, uuid.Version(4), entry.ID.Version())

			pass, err := base64.URLEncoding.DecodeString(entry.Passphrase)
			require.NoError(t, err, "passphrase must be URL-safe base64")
			assert.Len(t, pass, 32)
			assert.NotEqual(t, make([]byte, 32), pass)
		})
	}
}

func TestNewEntryIsRandom(t *testing.T) {
	secret, pubkey := testKey(0x10)

	first, err := NewEntry(secret, pubkey, true)
	require.NoError(t, err)

	second, err := NewEntry(secret, pubkey, true)
	require.NoError(t, err)

	assert.NotEqual(t, first.Passphrase, second.Passphrase)
	assert.NotEqual(t, first.ID, second.ID)
	assert.Equal(t, first.Name, second.Name)
}

func TestEntryEncrypt(t *testing.T) {
	tests := []struct {
		name       string
		seed       byte
		insecure   bool
		iterations int
	}{
		{name: "insecure", seed: 0x20, insecure: true, iterations: InsecureIterations},
		{name: "secure", seed: 0x40, insecure: false, iterations: SecureIterations},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			secret, pubkey := testKey(tt.seed)

			entry, err := NewEntry(secret, pubkey, tt.insecure)
			require.NoError(t, err)

			data, err := entry.Encrypt()
			require.NoError(t, err)

			// Compact JSON: one line, no indentation.
			var compact bytes.Buffer

			require.NoError(t, json.Compact(&compact, data))
			assert.Equal(t, compact.String(), string(data))

			var ks keystorev4.Keystore

			require.NoError(t, json.Unmarshal(data, &ks))

			assert.Equal(t, uint(4), ks.Version)
			assert.Empty(t, ks.Path)
			assert.Equal(t, "0x"+hex.EncodeToString(pubkey[:]), ks.Description)
			assert.Equal(t, pubkey[:], []byte(ks.Pubkey))
			assert.Equal(t, entry.ID, ks.UUID)

			assert.Equal(t, "pbkdf2", ks.Crypto.KDF.Function)
			assert.Equal(t, "sha256", ks.Crypto.Checksum.Function)
			assert.Equal(t, "aes-128-ctr", ks.Crypto.Cipher.Function)

			kdf, ok := ks.Crypto.KDF.Params.(*keystorev4.PBKDF2Params)
			require.True(t, ok, "kdf params are %T", ks.Crypto.KDF.Params)
			assert.Equal(t, tt.iterations, kdf.C)
			assert.Equal(t, 32, kdf.Dklen)
			assert.Equal(t, "hmac-sha256", kdf.Prf)
			assert.Len(t, kdf.Salt, 32)

			cipher, ok := ks.Crypto.Cipher.Params.(*keystorev4.AES128CTRParams)
			require.True(t, ok, "cipher params are %T", ks.Crypto.Cipher.Params)
			assert.Len(t, cipher.IV, 16)

			// The secret never appears in the clear.
			assert.NotEqual(t, secret[:], []byte(ks.Crypto.Cipher.Message))
			assert.NotContains(t, string(data), hex.EncodeToString(secret[:]))
			assert.NotContains(t, string(data), entry.Passphrase)

			decrypted, err := ks.Decrypt([]byte(entry.Passphrase))
			require.NoError(t, err)
			assert.Equal(t, secret[:], decrypted)

			_, err = ks.Decrypt([]byte(entry.Passphrase + "x"))
			require.ErrorIs(t, err, keystorev4.ChecksumMismatchErr)
		})
	}
}

// TestEntryEncryptFields checks the raw JSON, independent of the keystorev4 decoder: the
// field names and encodings are what the consensus clients read.
func TestEntryEncryptFields(t *testing.T) {
	secret, pubkey := testKey(0x30)

	entry, err := NewEntry(secret, pubkey, true)
	require.NoError(t, err)

	data, err := entry.Encrypt()
	require.NoError(t, err)

	var raw struct {
		Crypto struct {
			KDF struct {
				Function string `json:"function"`
				Params   struct {
					Dklen int    `json:"dklen"`
					C     int    `json:"c"`
					Prf   string `json:"prf"`
					Salt  string `json:"salt"`
				} `json:"params"`
				Message string `json:"message"`
			} `json:"kdf"`
		} `json:"crypto"`
		Description string  `json:"description"`
		Pubkey      string  `json:"pubkey"`
		Path        *string `json:"path"`
		UUID        string  `json:"uuid"`
		Version     int     `json:"version"`
	}

	require.NoError(t, json.Unmarshal(data, &raw))

	var top map[string]json.RawMessage

	require.NoError(t, json.Unmarshal(data, &top))

	keys := make([]string, 0, len(top))
	for key := range top {
		keys = append(keys, key)
	}

	assert.ElementsMatch(t,
		[]string{"crypto", "description", "pubkey", "path", "uuid", "version"}, keys)

	assert.Equal(t, 4, raw.Version)
	require.NotNil(t, raw.Path, "path must be present even when empty")
	assert.Empty(t, *raw.Path)
	assert.Equal(t, entry.PubHex(), raw.Description)
	assert.Equal(t, entry.PubHexBare(), raw.Pubkey)
	assert.Equal(t, entry.ID.String(), raw.UUID)

	assert.Equal(t, "pbkdf2", raw.Crypto.KDF.Function)
	assert.Equal(t, InsecureIterations, raw.Crypto.KDF.Params.C)
	assert.Equal(t, 32, raw.Crypto.KDF.Params.Dklen)
	assert.Equal(t, "hmac-sha256", raw.Crypto.KDF.Params.Prf)
	assert.Len(t, raw.Crypto.KDF.Params.Salt, 64)
	assert.Empty(t, raw.Crypto.KDF.Message)
}

func TestEntryEncryptIsRandom(t *testing.T) {
	secret, pubkey := testKey(0x50)

	entry, err := NewEntry(secret, pubkey, true)
	require.NoError(t, err)

	first, err := entry.Encrypt()
	require.NoError(t, err)

	second, err := entry.Encrypt()
	require.NoError(t, err)

	assert.NotEqual(t, string(first), string(second), "salt and IV are new on every call")

	for _, data := range [][]byte{first, second} {
		var ks keystorev4.Keystore

		require.NoError(t, json.Unmarshal(data, &ks))
		assert.Equal(t, entry.ID, ks.UUID)

		decrypted, err := ks.Decrypt([]byte(entry.Passphrase))
		require.NoError(t, err)
		assert.Equal(t, secret[:], decrypted)
	}
}

func TestEntryPubHex(t *testing.T) {
	tests := []struct {
		name string
		seed byte
	}{
		{name: "low bytes", seed: 0x00},
		{name: "high bytes", seed: 0xab},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			secret, pubkey := testKey(tt.seed)

			entry, err := NewEntry(secret, pubkey, true)
			require.NoError(t, err)

			bare := entry.PubHexBare()

			assert.Len(t, bare, 96)
			assert.Equal(t, strings.ToLower(bare), bare)
			assert.Equal(t, hex.EncodeToString(pubkey[:]), bare)
			assert.Equal(t, "0x"+bare, entry.PubHex())
			assert.Equal(t, "val_"+bare, entry.Name)
		})
	}
}
