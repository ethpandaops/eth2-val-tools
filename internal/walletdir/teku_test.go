package walletdir

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTeku(t *testing.T) {
	layout := &teku{}
	root := t.TempDir()
	entries := testEntries(t, 0x11, 0x99)

	assert.Equal(t, "teku", layout.Name())

	require.NoError(t, layout.Prepare(root))
	assert.Equal(t, []string{"d teku-keys", "d teku-secrets"}, treeShape(t, root))

	keystores := [][]byte{[]byte(`{"keystore":0}`), []byte(`{"keystore":1}`)}

	for i, entry := range entries {
		require.NoError(t, layout.WriteEntry(root, entry, keystores[i]))
	}

	require.NoError(t, layout.Finalize(root, entries))

	first, second := entries[0].PubHex(), entries[1].PubHex()

	assert.Equal(t, []string{
		"d teku-keys",
		"f teku-keys/" + first + ".json",
		"f teku-keys/" + second + ".json",
		"d teku-secrets",
		"f teku-secrets/" + first + ".txt",
		"f teku-secrets/" + second + ".txt",
	}, treeShape(t, root))

	for i, entry := range entries {
		pubHex := entry.PubHex()

		assert.Equal(t, keystores[i], readFile(t, root, "teku-keys", pubHex+".json"))
		assert.Equal(t, entry.Passphrase,
			string(readFile(t, root, "teku-secrets", pubHex+".txt")))
	}
}

func TestTekuErrors(t *testing.T) {
	layout := &teku{}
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
			name: "write without prepare",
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
