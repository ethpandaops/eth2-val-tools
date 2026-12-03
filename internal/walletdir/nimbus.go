package walletdir

import (
	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	nimbusKeysDir = "nimbus-keys"
	// nimbusKeystoreFile is the file name Nimbus requires for a keystore.
	nimbusKeystoreFile = "keystore.json"
)

// nimbus writes one directory per key holding its keystore. Nimbus reads the passphrases
// from the Lighthouse secrets directory.
//
//	nimbus-keys/0x<pubkey>/keystore.json
type nimbus struct{}

var _ Layout = (*nimbus)(nil)

// Name implements Layout.
func (*nimbus) Name() string {
	return "nimbus"
}

// Prepare implements Layout.
func (*nimbus) Prepare(root string) error {
	return makeDir(root, nimbusKeysDir)
}

// WriteEntry implements Layout.
func (*nimbus) WriteEntry(root string, entry *keystore.Entry, keystoreJSON []byte) error {
	pubHex := entry.PubHex()

	if err := makeDir(root, nimbusKeysDir, pubHex); err != nil {
		return err
	}

	return writeFile(keystoreJSON, root, nimbusKeysDir, pubHex, nimbusKeystoreFile)
}

// Finalize implements Layout.
func (*nimbus) Finalize(string, []*keystore.Entry) error {
	return nil
}
