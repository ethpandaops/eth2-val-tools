package walletdir

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/uuid"
	keystorev4 "github.com/protolambda/go-keystorev4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPrysm(t *testing.T) {
	const password = "prysm wallet password"

	layout := &prysm{password: password}
	root := t.TempDir()
	entries := testEntries(t, 0xc0, 0x10)

	assert.Equal(t, "prysm", layout.Name())

	require.NoError(t, layout.Prepare(root))

	for _, entry := range entries {
		require.NoError(t, layout.WriteEntry(root, entry, []byte("{}")))
	}

	assert.Equal(t,
		[]string{"d prysm", "d prysm/direct", "d prysm/direct/accounts"}, treeShape(t, root))

	require.NoError(t, layout.Finalize(root, entries))

	assert.Equal(t, []string{
		"d prysm",
		"d prysm/direct",
		"d prysm/direct/accounts",
		"f prysm/direct/accounts/all-accounts.keystore.json",
		"f prysm/keymanageropts.json",
	}, treeShape(t, root))

	assert.Equal(t, `{"direct_eip_version": "EIP-2335"}`,
		string(readFile(t, root, "prysm", "keymanageropts.json")))

	wallet := readFile(t, root, "prysm", "direct", "accounts", "all-accounts.keystore.json")

	t.Run("wallet keystore encoding", func(t *testing.T) {
		assert.True(t, strings.HasPrefix(string(wallet), "{\n\t\"crypto\": {\n\t\t\"kdf\": {"),
			"tab-indented JSON")
		assert.False(t, strings.HasSuffix(string(wallet), "\n"))

		var top map[string]json.RawMessage

		require.NoError(t, json.Unmarshal(wallet, &top))

		keys := make([]string, 0, len(top))
		for key := range top {
			keys = append(keys, key)
		}

		// The description and the public key are empty and left out.
		assert.ElementsMatch(t, []string{"crypto", "path", "uuid", "version"}, keys)
		assert.JSONEq(t, `""`, string(top["path"]))
		assert.JSONEq(t, `4`, string(top["version"]))

		var ks keystorev4.Keystore

		require.NoError(t, json.Unmarshal(wallet, &ks))

		assert.NotEqual(t, uuid.Nil, ks.UUID)
		assert.Equal(t, uuid.Version(4), ks.UUID.Version())
		assert.Equal(t, "sha256", ks.Crypto.Checksum.Function)
		assert.Equal(t, "aes-128-ctr", ks.Crypto.Cipher.Function)

		// The wallet always uses the full PBKDF2 work factor, also for insecure entries.
		kdf, ok := ks.Crypto.KDF.Params.(*keystorev4.PBKDF2Params)
		require.True(t, ok, "kdf params are %T", ks.Crypto.KDF.Params)
		assert.Equal(t, 262144, kdf.C)
		assert.Equal(t, 32, kdf.Dklen)
		assert.Equal(t, "hmac-sha256", kdf.Prf)

		for _, entry := range entries {
			assert.NotContains(t, string(wallet), entry.PubHexBare())
			assert.NotContains(t, string(wallet), password)
		}
	})

	t.Run("account store", func(t *testing.T) {
		plain := decryptKeystore(t, wallet, []byte(password))

		b64 := base64.StdEncoding.EncodeToString

		want := "{\n" +
			"\t\"private_keys\": [\n" +
			"\t\t\"" + b64(entries[0].Secret[:]) + "\",\n" +
			"\t\t\"" + b64(entries[1].Secret[:]) + "\"\n" +
			"\t],\n" +
			"\t\"public_keys\": [\n" +
			"\t\t\"" + b64(entries[0].Pubkey[:]) + "\",\n" +
			"\t\t\"" + b64(entries[1].Pubkey[:]) + "\"\n" +
			"\t]\n" +
			"}"

		assert.Equal(t, want, string(plain))

		var store prysmAccountStore

		require.NoError(t, json.Unmarshal(plain, &store))
		assert.Equal(t, [][]byte{entries[0].Secret[:], entries[1].Secret[:]}, store.PrivateKeys)
		assert.Equal(t, [][]byte{entries[0].Pubkey[:], entries[1].Pubkey[:]}, store.PublicKeys)
	})

	t.Run("wrong password", func(t *testing.T) {
		var ks keystorev4.Keystore

		require.NoError(t, json.Unmarshal(wallet, &ks))

		_, err := ks.Decrypt([]byte(password + "x"))
		require.ErrorIs(t, err, keystorev4.ChecksumMismatchErr)
	})
}

// TestPrysmEncryptAccounts covers the encryption without the files around it.
func TestPrysmEncryptAccounts(t *testing.T) {
	tests := []struct {
		name     string
		password string
		seeds    []byte
		want     string
	}{
		{
			// The old tool encoded the lists of an empty wallet as null.
			name:     "no accounts",
			password: "pw",
			seeds:    nil,
			want:     "{\n\t\"private_keys\": null,\n\t\"public_keys\": null\n}",
		},
		{
			name:     "empty password",
			password: "",
			seeds:    []byte{0x33},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layout := &prysm{password: tt.password}
			entries := testEntries(t, tt.seeds...)

			first, err := layout.encryptAccounts(entries)
			require.NoError(t, err)

			second, err := layout.encryptAccounts(entries)
			require.NoError(t, err)

			assert.NotEqual(t, string(first), string(second), "salt, IV and UUID are new")

			plain := decryptKeystore(t, first, []byte(tt.password))

			if tt.want != "" {
				assert.Equal(t, tt.want, string(plain))
			}

			var store prysmAccountStore

			require.NoError(t, json.Unmarshal(plain, &store))
			require.Len(t, store.PrivateKeys, len(entries))
			require.Len(t, store.PublicKeys, len(entries))

			for i, entry := range entries {
				assert.Equal(t, entry.Secret[:], store.PrivateKeys[i])
				assert.Equal(t, entry.Pubkey[:], store.PublicKeys[i])
			}
		})
	}
}

func TestPrysmErrors(t *testing.T) {
	layout := &prysm{password: "pw"}

	require.Error(t, layout.Prepare(blockedRoot(t)))
}
