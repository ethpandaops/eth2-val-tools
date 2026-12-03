package walletdir

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

func TestPubkeys(t *testing.T) {
	tests := []struct {
		name  string
		seeds []byte
		want  func(entries []*keystore.Entry) string
	}{
		{
			name:  "no entries",
			seeds: nil,
			want:  func([]*keystore.Entry) string { return `[]` },
		},
		{
			name:  "one entry",
			seeds: []byte{0x42},
			want: func(entries []*keystore.Entry) string {
				return `["` + entries[0].PubHex() + `"]`
			},
		},
		{
			name:  "entry order is kept, not sorted",
			seeds: []byte{0xc0, 0x10, 0x70},
			want: func(entries []*keystore.Entry) string {
				return `["` + entries[0].PubHex() + `","` + entries[1].PubHex() +
					`","` + entries[2].PubHex() + `"]`
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layout := &pubkeys{}
			root := t.TempDir()
			entries := testEntries(t, tt.seeds...)

			assert.Equal(t, "pubkeys", layout.Name())

			require.NoError(t, layout.Prepare(root))

			for _, entry := range entries {
				require.NoError(t, layout.WriteEntry(root, entry, []byte("{}")))
			}

			assert.Empty(t, treeShape(t, root), "nothing is written before Finalize")

			require.NoError(t, layout.Finalize(root, entries))

			assert.Equal(t, []string{"f pubkeys.json"}, treeShape(t, root))
			assert.Equal(t, tt.want(entries), string(readFile(t, root, "pubkeys.json")),
				"compact JSON without a trailing newline")
		})
	}
}

func TestPubkeysErrors(t *testing.T) {
	layout := &pubkeys{}

	require.Error(t, layout.Finalize(blockedRoot(t), testEntries(t, 0x42)))
}
