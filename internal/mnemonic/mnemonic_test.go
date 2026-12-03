package mnemonic

import (
	"encoding/hex"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tyler-smith/go-bip39"
)

const (
	// Public test mnemonics and seeds of the BIP-39 specification (passphrase "TREZOR"):
	// https://github.com/trezor/python-mnemonic/blob/master/vectors.json
	abandon12 = "abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon about"
	abandon12TrezorSeed = "c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e5349553" +
		"1f09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04"
	// Seed of the same mnemonic with an empty passphrase, as the classic commands use it.
	abandon12EmptySeed = "5eb00bbddcf069084889a8ab9155568165f5c453ccb85e70811aaed6f6da5fc1" +
		"9a5ac40b389cd370d086206dec8aa6c43daea6690f20ad3d8d48b2d2ce9e38e4"

	abandon24 = "abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon abandon abandon art"
	abandon24TrezorSeed = "bda85446c68413707090a52022edd26a1c9462295029f2e60cd7c4f2bbd30971" +
		"70af7a4d73245cafa9c3cca8d561a7c3de6f5d4a10be8ed2a5e608d68f92fcc8"
)

func TestGenerate(t *testing.T) {
	const runs = 16

	seen := make(map[string]struct{}, runs)

	for range runs {
		mnemonic, err := Generate()
		require.NoError(t, err)

		assert.Len(t, strings.Fields(mnemonic), 24)
		assert.Equal(t, strings.TrimSpace(mnemonic), mnemonic, "no surrounding whitespace")
		assert.NotContains(t, mnemonic, "\n")
		assert.True(t, bip39.IsMnemonicValid(mnemonic))

		entropy, err := bip39.EntropyFromMnemonic(mnemonic)
		require.NoError(t, err)
		assert.Len(t, entropy, EntropyBits/8)

		seed, err := Seed(mnemonic, "")
		require.NoError(t, err)
		assert.Len(t, seed, 64)

		seen[mnemonic] = struct{}{}
	}

	assert.Len(t, seen, runs, "every generated mnemonic is different")
}

func TestSeed(t *testing.T) {
	tests := []struct {
		name       string
		mnemonic   string
		passphrase string
		want       string
		wantErr    error
	}{
		{
			name:       "bip39 vector 12 words",
			mnemonic:   abandon12,
			passphrase: "TREZOR",
			want:       abandon12TrezorSeed,
		},
		{
			name:       "bip39 vector 24 words",
			mnemonic:   abandon24,
			passphrase: "TREZOR",
			want:       abandon24TrezorSeed,
		},
		{
			name:     "empty passphrase",
			mnemonic: abandon12,
			want:     abandon12EmptySeed,
		},
		{
			name:       "surrounding spaces are trimmed",
			mnemonic:   "   " + abandon12 + "  ",
			passphrase: "TREZOR",
			want:       abandon12TrezorSeed,
		},
		{
			name:       "surrounding newlines and tabs are trimmed",
			mnemonic:   "\n\t" + abandon12 + "\r\n",
			passphrase: "TREZOR",
			want:       abandon12TrezorSeed,
		},
		{
			name:     "trailing newline with empty passphrase",
			mnemonic: abandon12 + "\n",
			want:     abandon12EmptySeed,
		},
		{
			name:     "empty",
			mnemonic: "",
			wantErr:  ErrInvalid,
		},
		{
			name:     "only whitespace",
			mnemonic: " \n\t ",
			wantErr:  ErrInvalid,
		},
		{
			name:     "bad checksum",
			mnemonic: strings.TrimSuffix(abandon12, "about") + "abandon",
			wantErr:  ErrInvalid,
		},
		{
			name:     "word not in the word list",
			mnemonic: strings.Replace(abandon12, "abandon", "abandonn", 1),
			wantErr:  ErrInvalid,
		},
		{
			name:     "wrong number of words",
			mnemonic: strings.TrimSuffix(abandon12, " about"),
			wantErr:  ErrInvalid,
		},
		{
			name:       "invalid with passphrase",
			mnemonic:   "not a mnemonic",
			passphrase: "TREZOR",
			wantErr:    ErrInvalid,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			seed, err := Seed(tt.mnemonic, tt.passphrase)

			if tt.wantErr != nil {
				require.ErrorIs(t, err, tt.wantErr)
				assert.Nil(t, seed)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tt.want, hex.EncodeToString(seed))
		})
	}
}

// The passphrase is part of the seed and is used as given (not trimmed).
func TestSeedPassphrase(t *testing.T) {
	plain, err := Seed(abandon12, "")
	require.NoError(t, err)

	trezor, err := Seed(abandon12, "TREZOR")
	require.NoError(t, err)

	padded, err := Seed(abandon12, " TREZOR ")
	require.NoError(t, err)

	assert.NotEqual(t, plain, trezor)
	assert.NotEqual(t, trezor, padded)
}
