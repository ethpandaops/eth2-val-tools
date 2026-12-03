package walletdir

import (
	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	tekuKeysDir    = "teku-keys"
	tekuSecretsDir = "teku-secrets"
)

// teku writes the keystores into one directory without nesting, and a directory that maps
// the name of each keystore to a .txt file with its passphrase:
//
//	teku-keys/0x<pubkey>.json
//	teku-secrets/0x<pubkey>.txt
type teku struct{}

var _ Layout = (*teku)(nil)

// Name implements Layout.
func (*teku) Name() string {
	return "teku"
}

// Prepare implements Layout.
func (*teku) Prepare(root string) error {
	if err := makeDir(root, tekuKeysDir); err != nil {
		return err
	}

	return makeDir(root, tekuSecretsDir)
}

// WriteEntry implements Layout.
func (*teku) WriteEntry(root string, entry *keystore.Entry, keystoreJSON []byte) error {
	pubHex := entry.PubHex()

	if err := writeFile(keystoreJSON, root, tekuKeysDir, pubHex+".json"); err != nil {
		return err
	}

	return writeFile([]byte(entry.Passphrase), root, tekuSecretsDir, pubHex+".txt")
}

// Finalize implements Layout.
func (*teku) Finalize(string, []*keystore.Entry) error {
	return nil
}
