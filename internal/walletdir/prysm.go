package walletdir

import (
	"encoding/json"
	"fmt"
	"path/filepath"

	"github.com/google/uuid"
	keystorev4 "github.com/protolambda/go-keystorev4"

	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	prysmDir = "prysm"
	// prysmAccountsFile is the single keystore holding all accounts of the wallet.
	prysmAccountsFile = "all-accounts.keystore.json"
	// prysmOptionsFile tells Prysm which kind of wallet the directory is.
	prysmOptionsFile = "keymanageropts.json"
	prysmOptions     = `{"direct_eip_version": "EIP-2335"}`
	// prysmKeystoreVersion is the EIP-2335 version of the accounts keystore.
	prysmKeystoreVersion = 4
	// prysmIndent is the JSON indentation of the account store and of its keystore.
	prysmIndent = "\t"
)

// prysmAccountsPath is the directory of the accounts keystore, relative to the root.
var prysmAccountsPath = filepath.Join(prysmDir, "direct", "accounts")

// prysmAccountStore is the content of a Prysm wallet: all secret keys and all public keys
// as two parallel lists. Prysm does not load individual keystores as accounts; it encodes
// this store as JSON and encrypts those bytes exactly like a single secret key.
type prysmAccountStore struct {
	PrivateKeys [][]byte `json:"private_keys"`
	PublicKeys  [][]byte `json:"public_keys"`
}

// prysm writes all entries as one Prysm wallet, encrypted with the wallet password, and
// the configuration that goes with it:
//
//	prysm/direct/accounts/all-accounts.keystore.json
//	prysm/keymanageropts.json
type prysm struct {
	password string
}

var _ Layout = (*prysm)(nil)

// Name implements Layout.
func (*prysm) Name() string {
	return "prysm"
}

// Prepare implements Layout.
func (*prysm) Prepare(root string) error {
	return makeDir(root, prysmAccountsPath)
}

// WriteEntry implements Layout.
func (*prysm) WriteEntry(string, *keystore.Entry, []byte) error {
	return nil
}

// Finalize implements Layout.
func (p *prysm) Finalize(root string, entries []*keystore.Entry) error {
	wallet, err := p.encryptAccounts(entries)
	if err != nil {
		return err
	}

	if err := writeFile(wallet, root, prysmAccountsPath, prysmAccountsFile); err != nil {
		return err
	}

	return writeFile([]byte(prysmOptions), root, prysmDir, prysmOptionsFile)
}

// encryptAccounts returns the EIP-2335 keystore of the account store of entries.
func (p *prysm) encryptAccounts(entries []*keystore.Entry) ([]byte, error) {
	var store prysmAccountStore

	// The lists of a wallet without accounts stay nil and encode as null.
	if len(entries) > 0 {
		store.PrivateKeys = make([][]byte, 0, len(entries))
		store.PublicKeys = make([][]byte, 0, len(entries))
	}

	for _, entry := range entries {
		store.PrivateKeys = append(store.PrivateKeys, entry.Secret[:])
		store.PublicKeys = append(store.PublicKeys, entry.Pubkey[:])
	}

	// The secret keys are the content of the wallet; the encoding is encrypted below and
	// never leaves this function in the clear.
	storeJSON, err := json.MarshalIndent(&store, "", prysmIndent) //nolint:gosec // G117, see above
	if err != nil {
		return nil, fmt.Errorf("failed to encode account store: %w", err)
	}

	kdfParams, err := keystorev4.NewPBKDF2Params()
	if err != nil {
		return nil, fmt.Errorf("failed to create PBKDF2 params: %w", err)
	}

	cipherParams, err := keystorev4.NewAES128CTRParams()
	if err != nil {
		return nil, fmt.Errorf("failed to create AES128CTR params: %w", err)
	}

	crypto, err := keystorev4.Encrypt(storeJSON, []byte(p.password),
		kdfParams, keystorev4.Sha256ChecksumParams, cipherParams)
	if err != nil {
		return nil, fmt.Errorf("failed to encrypt account store: %w", err)
	}

	id, err := uuid.NewRandom()
	if err != nil {
		return nil, fmt.Errorf("failed to generate wallet UUID: %w", err)
	}

	wallet, err := json.MarshalIndent(&keystorev4.Keystore{
		Crypto:      *crypto,
		Description: "",
		Pubkey:      nil,
		Path:        "",
		UUID:        id,
		Version:     prysmKeystoreVersion,
	}, "", prysmIndent)
	if err != nil {
		return nil, fmt.Errorf("failed to encode wallet keystore: %w", err)
	}

	return wallet, nil
}
