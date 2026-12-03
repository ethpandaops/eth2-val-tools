package walletdir

import (
	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	lighthouseKeysDir    = "keys"
	lighthouseSecretsDir = "secrets"
	// lighthouseKeystoreFile is the file name Lighthouse requires for a keystore.
	lighthouseKeystoreFile = "voting-keystore.json"
)

// lighthouse writes one directory per key holding its keystore, and a directory that maps
// each public key to a file with the passphrase of its keystore:
//
//	keys/0x<pubkey>/voting-keystore.json
//	secrets/0x<pubkey>
type lighthouse struct{}

var _ Layout = (*lighthouse)(nil)

// Name implements Layout.
func (*lighthouse) Name() string {
	return "lighthouse"
}

// Prepare implements Layout.
func (*lighthouse) Prepare(root string) error {
	if err := makeDir(root, lighthouseKeysDir); err != nil {
		return err
	}

	return makeDir(root, lighthouseSecretsDir)
}

// WriteEntry implements Layout.
func (*lighthouse) WriteEntry(root string, entry *keystore.Entry, keystoreJSON []byte) error {
	pubHex := entry.PubHex()

	if err := makeDir(root, lighthouseKeysDir, pubHex); err != nil {
		return err
	}

	err := writeFile(keystoreJSON, root, lighthouseKeysDir, pubHex, lighthouseKeystoreFile)
	if err != nil {
		return err
	}

	return writeFile([]byte(entry.Passphrase), root, lighthouseSecretsDir, pubHex)
}

// Finalize implements Layout.
func (*lighthouse) Finalize(string, []*keystore.Entry) error {
	return nil
}
