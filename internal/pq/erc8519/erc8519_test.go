package erc8519

import (
	"encoding/hex"
	"encoding/json"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	testPassword = "7465737470617373776f7264f09f9491"
	testSalt     = "d4e56740f876aef8c010b86a40d5f56745a118d0906a34e69aec8c0db1cb8fa3"
	testIV       = "264daa3f303d7259501c93d997d84fe6"
	testSecret   = "78897286a417216b2c8fed7023496767bff03e25ce194c3c8123ab1a93feaed1"
	testPubkey   = "a7bf79c61f70c4fa58f1ada34499a949a72a7b582800e8e0ff40c6fe75454b44d343a50f126e1d06"
	testPath     = "m/5326/3600/1/0/0"
)

// testLeaves are the leaves testPubkey is the public key of testSecret over.
var testLeaves = pq.Range{First: 0, Last: 15}

func mustHex(t *testing.T, s string) []byte {
	t.Helper()

	b, err := hex.DecodeString(s)
	require.NoError(t, err)

	return b
}

// fastKDF is a PBKDF2 module with a single iteration, for tests that are not about the KDF.
func fastKDF(t *testing.T) Module {
	t.Helper()

	kdf := PBKDF2(mustHex(t, testSalt))
	kdf.Params["c"] = 1

	return kdf
}

func TestKeystoreVectors(t *testing.T) {
	tests := []struct {
		name     string
		kdf      Module
		id       string
		checksum string
		cipher   string
		kdfJSON  string
	}{
		{
			name: "scrypt",
			kdf: Module{Function: "scrypt", Params: map[string]any{
				"dklen": 64, "n": 262144, "p": 1, "r": 8, "salt": testSalt,
			}},
			id:       "8c5b9f4a-2f0e-4b6d-9a3c-1e7d5f2b8a60",
			checksum: "beacf7fc11c7cc9d51031d749e111ba5fcbd0d7afc7e4bac9d071b4deb3a1003",
			cipher:   "418939abcc4966a0a8e8a9963704429ba647c66579fe594b08964fa5dbce5fb2",
			kdfJSON: `{"function":"scrypt","params":{"dklen":64,"n":262144,"p":1,"r":8,` +
				`"salt":"` + testSalt + `"},"message":""}`,
		},
		{
			name: "pbkdf2",
			kdf: Module{Function: "pbkdf2", Params: map[string]any{
				"dklen": 64, "c": 262144, "prf": "hmac-sha256", "salt": testSalt,
			}},
			id:       "3e1f7a92-6c4d-4b8e-b5a1-9d2c0f6e7b34",
			checksum: "a205b2c54f55e442302f1b9757abdb17e218c19ec0c507c15bcaea08022c0168",
			cipher:   "8e4864769eed6c16d233a8f0a3ae8b273d0369f9acc79a562d171ab1b132e1b8",
			kdfJSON: `{"function":"pbkdf2","params":{"c":262144,"dklen":64,` +
				`"prf":"hmac-sha256","salt":"` + testSalt + `"},"message":""}`,
		},
	}

	password := mustHex(t, testPassword)
	secret := [32]byte(mustHex(t, testSecret))
	pubkey := [xmss.PublicKeySize]byte(mustHex(t, testPubkey))

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ks, err := Encrypt(secret, password, tt.kdf, mustHex(t, testIV), pubkey, testPath,
				uuid.MustParse(tt.id), "")
			require.NoError(t, err)

			assert.Equal(t, tt.checksum, ks.Crypto.Checksum.Message)
			assert.Equal(t, tt.cipher, ks.Crypto.Cipher.Message)
			assert.Equal(t, 5, ks.Version)
			assert.Equal(t, "leanxmss", ks.Scheme)
			assert.Equal(t, testPubkey, ks.Pubkey)
			assert.Equal(t, tt.id, ks.UUID)
			assert.Equal(t, testPath, ks.Path)

			data, err := json.Marshal(ks)
			require.NoError(t, err)

			// The field order is part of the file format the old tool wrote.
			want := `{"crypto":{"kdf":` + tt.kdfJSON +
				`,"checksum":{"function":"sha256","params":{},"message":"` + tt.checksum +
				`"},"cipher":{"function":"aes-256-ctr","params":{"iv":"` + testIV +
				`"},"message":"` + tt.cipher + `"}},"description":"","scheme":"leanxmss",` +
				`"pubkey":"` + testPubkey + `","path":"` + testPath + `","uuid":"` + tt.id +
				`","version":5}`
			assert.Equal(t, want, string(data))

			// With leanXMSS support this also checks the public key of the seed.
			got, err := Decrypt(data, password, testLeaves)
			require.NoError(t, err)
			assert.Equal(t, secret, got)

			got, err = Decrypt(data, []byte("wrong"), testLeaves)
			require.ErrorIs(t, err, ErrInvalidPassword)
			assert.Equal(t, [32]byte{}, got)

			t.Run("other public key", func(t *testing.T) {
				if !xmss.Supported {
					t.Skip("this build has no leanXMSS support: Decrypt does not check " +
						"the public key")
				}

				ks.Pubkey = "00" + ks.Pubkey[2:]
				data, err := json.Marshal(ks)
				require.NoError(t, err)

				got, err := Decrypt(data, password, testLeaves)
				require.EqualError(t, err,
					"the public key of the decrypted seed over the leaves 0:15 is not the keystore's")
				assert.Equal(t, [32]byte{}, got)
			})
		})
	}
}

func TestPBKDF2(t *testing.T) {
	salt := mustHex(t, testSalt)

	assert.Equal(t, Module{
		Function: "pbkdf2",
		Params: map[string]any{
			"dklen": 64, "c": 262144, "prf": "hmac-sha256", "salt": testSalt,
		},
		Message: "",
	}, PBKDF2(salt))
}

func TestNew(t *testing.T) {
	secret := [32]byte(mustHex(t, testSecret))
	pubkey := [xmss.PublicKeySize]byte(mustHex(t, testPubkey))
	path := erc8517.AccountPath(1, erc8517.RoleValidator, 0)

	ks, err := New(secret, "password", pubkey, path)
	require.NoError(t, err)

	assert.Equal(t, Version, ks.Version)
	assert.Equal(t, Scheme, ks.Scheme)
	assert.Equal(t, testPubkey, ks.Pubkey)
	assert.Equal(t, "0x"+testPubkey, ks.Description)
	assert.Equal(t, testPath, ks.Path)

	id, err := uuid.Parse(ks.UUID)
	require.NoError(t, err)
	assert.Equal(t, uuid.Version(4), id.Version())

	salt, ok := ks.Crypto.KDF.Params["salt"].(string)
	require.True(t, ok)
	assert.Len(t, salt, 64)
	assert.NotEqual(t, hex.EncodeToString(make([]byte, 32)), salt)

	iv, ok := ks.Crypto.Cipher.Params["iv"].(string)
	require.True(t, ok)
	assert.Len(t, iv, 32)
	assert.NotEqual(t, hex.EncodeToString(make([]byte, 16)), iv)

	kdf := PBKDF2(mustHex(t, salt))
	assert.Equal(t, kdf, ks.Crypto.KDF)
	assert.Equal(t, "sha256", ks.Crypto.Checksum.Function)
	assert.Equal(t, Cipher, ks.Crypto.Cipher.Function)
	assert.NotEqual(t, testSecret, ks.Crypto.Cipher.Message)

	data, err := json.Marshal(ks)
	require.NoError(t, err)

	got, err := Decrypt(data, []byte("password"), testLeaves)
	require.NoError(t, err)
	assert.Equal(t, secret, got)
}

func TestEncryptRejects(t *testing.T) {
	iv := mustHex(t, testIV)

	tests := []struct {
		name    string
		kdf     func(kdf Module) Module
		iv      []byte
		wantErr string
	}{
		{
			name:    "short iv",
			iv:      iv[:15],
			wantErr: "iv must be 16 bytes",
		},
		{
			name:    "unknown kdf",
			kdf:     func(kdf Module) Module { kdf.Function = "argon2"; return kdf },
			wantErr: `unsupported kdf "argon2"`,
		},
		{
			name:    "missing dklen",
			kdf:     func(kdf Module) Module { delete(kdf.Params, "dklen"); return kdf },
			wantErr: `kdf param "dklen" is missing`,
		},
		{
			name:    "dklen of 32",
			kdf:     func(kdf Module) Module { kdf.Params["dklen"] = 32; return kdf },
			wantErr: "dklen must be 64, got 32",
		},
		{
			name:    "salt is not hex",
			kdf:     func(kdf Module) Module { kdf.Params["salt"] = "zz"; return kdf },
			wantErr: "bad salt: encoding/hex: invalid byte: U+007A 'z'",
		},
		{
			name:    "missing pbkdf2 iterations",
			kdf:     func(kdf Module) Module { delete(kdf.Params, "c"); return kdf },
			wantErr: `kdf param "c" is missing`,
		},
		{
			name:    "fractional pbkdf2 iterations",
			kdf:     func(kdf Module) Module { kdf.Params["c"] = 1.5; return kdf },
			wantErr: `kdf param "c" is not an integer`,
		},
		{
			name:    "unknown prf",
			kdf:     func(kdf Module) Module { kdf.Params["prf"] = "hmac-sha512"; return kdf },
			wantErr: `unsupported prf "hmac-sha512"`,
		},
		{
			name: "missing scrypt n",
			kdf: func(kdf Module) Module {
				kdf.Function = "scrypt"
				kdf.Params["r"], kdf.Params["p"] = 8, 1

				return kdf
			},
			wantErr: `kdf param "n" is missing`,
		},
		{
			name: "missing scrypt r",
			kdf: func(kdf Module) Module {
				kdf.Function = "scrypt"
				kdf.Params["n"], kdf.Params["p"] = 2, 1

				return kdf
			},
			wantErr: `kdf param "r" is missing`,
		},
		{
			name: "missing scrypt p",
			kdf: func(kdf Module) Module {
				kdf.Function = "scrypt"
				kdf.Params["n"], kdf.Params["r"] = 2, 8

				return kdf
			},
			wantErr: `kdf param "p" is missing`,
		},
		{
			name: "scrypt n is not a power of two",
			kdf: func(kdf Module) Module {
				kdf.Function = "scrypt"
				kdf.Params["n"], kdf.Params["r"], kdf.Params["p"] = 3, 8, 1

				return kdf
			},
			wantErr: "failed to derive the decryption key with scrypt: " +
				"scrypt: N must be > 1 and a power of 2",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			kdf := fastKDF(t)
			if tt.kdf != nil {
				kdf = tt.kdf(kdf)
			}

			useIV := iv
			if tt.iv != nil {
				useIV = tt.iv
			}

			ks, err := Encrypt([32]byte{1}, []byte("password"), kdf, useIV, [xmss.PublicKeySize]byte{2},
				testPath, uuid.Nil, "")
			require.EqualError(t, err, tt.wantErr)
			assert.Nil(t, ks)
		})
	}
}

func TestDecryptRejects(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(ks *Keystore)
		wantErr string
	}{
		{
			name:    "version 4",
			mutate:  func(ks *Keystore) { ks.Version = 4 },
			wantErr: "unsupported keystore version 4",
		},
		{
			name:    "other scheme",
			mutate:  func(ks *Keystore) { ks.Scheme = "bls" },
			wantErr: `unknown scheme "bls"`,
		},
		{
			name:    "other cipher",
			mutate:  func(ks *Keystore) { ks.Crypto.Cipher.Function = "aes-128-ctr" },
			wantErr: `unsupported cipher "aes-128-ctr"`,
		},
		{
			name:    "unknown kdf",
			mutate:  func(ks *Keystore) { ks.Crypto.KDF.Function = "argon2" },
			wantErr: `unsupported kdf "argon2"`,
		},
		{
			name:    "kdf without params",
			mutate:  func(ks *Keystore) { ks.Crypto.KDF.Params = nil },
			wantErr: `kdf param "dklen" is missing`,
		},
		{
			name:    "dklen as a string",
			mutate:  func(ks *Keystore) { ks.Crypto.KDF.Params["dklen"] = "64" },
			wantErr: `kdf param "dklen" is missing`,
		},
		{
			name:    "fractional dklen",
			mutate:  func(ks *Keystore) { ks.Crypto.KDF.Params["dklen"] = 64.5 },
			wantErr: `kdf param "dklen" is not an integer`,
		},
		{
			name:    "cipher message is not hex",
			mutate:  func(ks *Keystore) { ks.Crypto.Cipher.Message = "zz" },
			wantErr: "bad cipher message",
		},
		{
			name: "cipher message of 31 bytes",
			mutate: func(ks *Keystore) {
				ks.Crypto.Cipher.Message = ks.Crypto.Cipher.Message[2:]
			},
			wantErr: "bad cipher message",
		},
		{
			name: "changed cipher message",
			mutate: func(ks *Keystore) {
				ks.Crypto.Cipher.Message = "00" + ks.Crypto.Cipher.Message[2:]
			},
			wantErr: "invalid password",
		},
		{
			name: "changed checksum",
			mutate: func(ks *Keystore) {
				ks.Crypto.Checksum.Message = "00" + ks.Crypto.Checksum.Message[2:]
			},
			wantErr: "invalid password",
		},
		{
			name:    "iv is not hex",
			mutate:  func(ks *Keystore) { ks.Crypto.Cipher.Params["iv"] = "zz" },
			wantErr: "bad iv",
		},
		{
			name:    "iv of 15 bytes",
			mutate:  func(ks *Keystore) { ks.Crypto.Cipher.Params["iv"] = testIV[2:] },
			wantErr: "bad iv",
		},
		{
			name:    "missing iv",
			mutate:  func(ks *Keystore) { ks.Crypto.Cipher.Params = nil },
			wantErr: "bad iv",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ks, err := Encrypt([32]byte{1}, []byte("password"), fastKDF(t), mustHex(t, testIV),
				[xmss.PublicKeySize]byte{2}, testPath, uuid.Nil, "")
			require.NoError(t, err)

			tt.mutate(ks)

			data, err := json.Marshal(ks)
			require.NoError(t, err)

			got, err := Decrypt(data, []byte("password"), testLeaves)
			require.EqualError(t, err, tt.wantErr)
			assert.Equal(t, [32]byte{}, got)
		})
	}

	t.Run("not json", func(t *testing.T) {
		_, err := Decrypt([]byte("{"), []byte("password"), testLeaves)
		require.ErrorContains(t, err, "failed to decode the keystore: ")
	})
}
