package walletdir

import (
	"encoding/json"
	"fmt"

	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const pubkeysFile = "pubkeys.json"

// pubkeys writes the public keys of all entries, in entry order, as a compact JSON array
// of 0x-prefixed hex strings:
//
//	pubkeys.json
type pubkeys struct{}

var _ Layout = (*pubkeys)(nil)

// Name implements Layout.
func (*pubkeys) Name() string {
	return "pubkeys"
}

// Prepare implements Layout.
func (*pubkeys) Prepare(string) error {
	return nil
}

// WriteEntry implements Layout.
func (*pubkeys) WriteEntry(string, *keystore.Entry, []byte) error {
	return nil
}

// Finalize implements Layout.
func (*pubkeys) Finalize(root string, entries []*keystore.Entry) error {
	list := make([]string, 0, len(entries))
	for _, entry := range entries {
		list = append(list, entry.PubHex())
	}

	data, err := json.Marshal(list)
	if err != nil {
		return fmt.Errorf("failed to encode public keys: %w", err)
	}

	return writeFile(data, root, pubkeysFile)
}
