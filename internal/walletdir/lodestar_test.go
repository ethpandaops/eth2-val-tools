package walletdir

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLodestar(t *testing.T) {
	layout := &lodestar{}
	root := t.TempDir()
	entries := testEntries(t, 0x11, 0x99)

	assert.Equal(t, "lodestar", layout.Name())

	require.NoError(t, layout.Prepare(root))
	assert.Equal(t, []string{"d lodestar-secrets"}, treeShape(t, root))

	for _, entry := range entries {
		require.NoError(t, layout.WriteEntry(root, entry, []byte(`{"keystore":true}`)))
	}

	require.NoError(t, layout.Finalize(root, entries))

	assert.Equal(t, []string{
		"d lodestar-secrets",
		"f lodestar-secrets/" + entries[0].PubHex(),
		"f lodestar-secrets/" + entries[1].PubHex(),
	}, treeShape(t, root))

	for _, entry := range entries {
		assert.Equal(t, entry.Passphrase,
			string(readFile(t, root, "lodestar-secrets", entry.PubHex())))
	}
}

func TestLodestarErrors(t *testing.T) {
	layout := &lodestar{}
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
			run:  func(root string) error { return layout.WriteEntry(root, entry, nil) },
			root: func(t *testing.T) string { t.Helper(); return t.TempDir() },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Error(t, tt.run(tt.root(t)))
		})
	}
}
