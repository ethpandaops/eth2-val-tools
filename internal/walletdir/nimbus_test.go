package walletdir

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNimbus(t *testing.T) {
	layout := &nimbus{}
	root := t.TempDir()
	entries := testEntries(t, 0x11, 0x99)

	assert.Equal(t, "nimbus", layout.Name())

	require.NoError(t, layout.Prepare(root))
	assert.Equal(t, []string{"d nimbus-keys"}, treeShape(t, root))

	keystores := [][]byte{[]byte(`{"keystore":0}`), []byte(`{"keystore":1}`)}

	for i, entry := range entries {
		require.NoError(t, layout.WriteEntry(root, entry, keystores[i]))
	}

	require.NoError(t, layout.Finalize(root, entries))

	first, second := entries[0].PubHex(), entries[1].PubHex()

	assert.Equal(t, []string{
		"d nimbus-keys",
		"d nimbus-keys/" + first,
		"f nimbus-keys/" + first + "/keystore.json",
		"d nimbus-keys/" + second,
		"f nimbus-keys/" + second + "/keystore.json",
	}, treeShape(t, root))

	for i, entry := range entries {
		assert.Equal(t, keystores[i],
			readFile(t, root, "nimbus-keys", entry.PubHex(), "keystore.json"))
	}
}

func TestNimbusErrors(t *testing.T) {
	layout := &nimbus{}
	entry := testEntry(t, 0x11)

	tests := []struct {
		name string
		run  func(root string) error
	}{
		{
			name: "prepare below a file",
			run:  layout.Prepare,
		},
		{
			name: "write below a file",
			run:  func(root string) error { return layout.WriteEntry(root, entry, []byte("{}")) },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Error(t, tt.run(blockedRoot(t)))
		})
	}
}
