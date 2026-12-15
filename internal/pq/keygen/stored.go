package keygen

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// Stored reads the keys a Generator wrote to a directory, for the accounts of one seed,
// chain and role. It is safe for concurrent use. Close releases its files.
type Stored struct {
	base   string
	leaves pq.Range
	slots  pq.Range
	hasVRF bool
	keys   *recordFile
	caches *recordFile // nil when the directory has no tree caches
}

// OpenStored opens the key files of the accounts of seed on a chain with a role in dir.
func OpenStored(dir string, seed []byte, chainID uint64, role erc8517.Role) (*Stored, error) {
	s := &Stored{base: filepath.Join(dir, FileBase(seed, chainID, role))}

	//nolint:gosec // G304: the path is in the directory the caller asked for.
	data, err := os.ReadFile(s.base + paramsFileExt)
	if err != nil {
		return nil, fmt.Errorf("no keys of pq-keys for these accounts: %w", err)
	}

	var params Params

	if err := json.Unmarshal(data, &params); err != nil {
		return nil, fmt.Errorf("failed to decode %s: %w", s.base+paramsFileExt, err)
	}

	if err := checkLeanVM(s.base+paramsFileExt, params); err != nil {
		return nil, err
	}

	if s.leaves, err = pq.ParseRange(params.XMSSLeaves); err != nil {
		return nil, fmt.Errorf("bad leanXMSS leaves in %s: %w", s.base+paramsFileExt, err)
	}

	if s.hasVRF = params.VRFSlots != ""; s.hasVRF {
		if s.slots, err = pq.ParseRange(params.VRFSlots); err != nil {
			return nil, fmt.Errorf("bad VRF slots in %s: %w", s.base+paramsFileExt, err)
		}
	}

	if s.keys, err = openRecordFileForRead(s.base+keyFileExt, KeyRecordSize); err != nil {
		return nil, err
	}

	s.caches, err = openRecordFileForRead(s.base+cacheFileExt, xmss.CacheSize(s.leaves))
	if errors.Is(err, os.ErrNotExist) {
		s.caches, err = nil, nil
	}

	if err != nil {
		return nil, errors.Join(err, s.keys.Close())
	}

	return s, nil
}

// Leaves is the range of leaves the leanXMSS keys were built over.
func (s *Stored) Leaves() pq.Range {
	return s.leaves
}

// VRFSlots is the range of slots the VRF keys were built over, and whether the accounts
// have VRF keys.
func (s *Stored) VRFSlots() (pq.Range, bool) {
	return s.slots, s.hasVRF
}

// PublicKey returns the leanXMSS public key of an account.
func (s *Stored) PublicKey(account uint64) ([xmss.PublicKeySize]byte, error) {
	record, err := s.keys.ReadAt(account, 0, pubkeySize)
	if err != nil {
		return [pubkeySize]byte{}, err
	}

	pubkey := [pubkeySize]byte(record)
	if pubkey == [pubkeySize]byte{} {
		return pubkey, fmt.Errorf("%s has no leanXMSS key of account %d", s.base+keyFileExt, account)
	}

	return pubkey, nil
}

// VRFRoot returns the root of the VRF key of an account.
func (s *Stored) VRFRoot(account uint64) ([rootSize]byte, error) {
	record, err := s.keys.ReadAt(account, pubkeySize, rootSize)
	if err != nil {
		return [rootSize]byte{}, err
	}

	root := [rootSize]byte(record)
	if root == [rootSize]byte{} {
		return root, fmt.Errorf("%s has no VRF key of account %d", s.base+keyFileExt, account)
	}

	return root, nil
}

// TreeCache returns the tree cache of the leanXMSS key of an account, from which the key
// is loaded without building its tree.
func (s *Stored) TreeCache(account uint64) ([]byte, error) {
	if s.caches == nil {
		return nil, fmt.Errorf("no leanXMSS tree caches (%s): they are written by pq-keys --xmss-cache",
			s.base+cacheFileExt)
	}

	return s.caches.Read(account)
}

// Close closes the files.
func (s *Stored) Close() error {
	err := s.keys.Close()

	if s.caches != nil {
		err = errors.Join(err, s.caches.Close())
	}

	return err
}
