package walletdir

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLighthouse(t *testing.T) {
	layout := &lighthouse{}
	root := t.TempDir()
	entries := testEntries(t, 0x11, 0x99)

	assert.Equal(t, "lighthouse", layout.Name())

	require.NoError(t, layout.Prepare(root))
	assert.Equal(t, []string{"d keys", "d secrets"}, treeShape(t, root))

	keystores := [][]byte{[]byte(`{"keystore":0}`), []byte(`{"keystore":1}`)}

	for i, entry := range entries {
		require.NoError(t, layout.WriteEntry(root, entry, keystores[i]))
	}

	require.NoError(t, layout.Finalize(root, entries))

	first, second := entries[0].PubHex(), entries[1].PubHex()

	assert.Equal(t, []string{
		"d keys",
		"d keys/" + first,
		"f keys/" + first + "/voting-keystore.json",
		"d keys/" + second,
		"f keys/" + second + "/voting-keystore.json",
		"d secrets",
		"f secrets/" + first,
		"f secrets/" + second,
	}, treeShape(t, root))

	for i, entry := range entries {
		pubHex := entry.PubHex()

		assert.Equal(t, keystores[i], readFile(t, root, "keys", pubHex, "voting-keystore.json"))
		assert.Equal(t, entry.Passphrase, string(readFile(t, root, "secrets", pubHex)),
			"the secret is the bare passphrase, without a newline")
	}
}

func TestLighthouseErrors(t *testing.T) {
	layout := &lighthouse{}
	entry := testEntry(t, 0x11)

	tests := []struct {
		name string
		run  func(root string) error
		root func(t *testing.T) string
	}{
		{
			name: "prepare below a file",
			run:  layout.Prepare,
			root: blockedRoot,
		},
		{
			name: "write below a file",
			run:  func(root string) error { return layout.WriteEntry(root, entry, []byte("{}")) },
			root: blockedRoot,
		},
		{
			name: "write without the secrets directory",
			run:  func(root string) error { return layout.WriteEntry(root, entry, []byte("{}")) },
			root: func(t *testing.T) string { t.Helper(); return t.TempDir() },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Error(t, tt.run(tt.root(t)))
		})
	}
}
