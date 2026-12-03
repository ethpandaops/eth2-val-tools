package walletdir

import (
	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const lodestarSecretsDir = "lodestar-secrets"

// lodestar writes a directory that maps each public key to a file with the passphrase of
// its keystore. Lodestar reads the keystores from the Lighthouse keys directory.
//
//	lodestar-secrets/0x<pubkey>
type lodestar struct{}

var _ Layout = (*lodestar)(nil)

// Name implements Layout.
func (*lodestar) Name() string {
	return "lodestar"
}

// Prepare implements Layout.
func (*lodestar) Prepare(root string) error {
	return makeDir(root, lodestarSecretsDir)
}

// WriteEntry implements Layout.
func (*lodestar) WriteEntry(root string, entry *keystore.Entry, _ []byte) error {
	return writeFile([]byte(entry.Passphrase), root, lodestarSecretsDir, entry.PubHex())
}

// Finalize implements Layout.
func (*lodestar) Finalize(string, []*keystore.Entry) error {
	return nil
}
