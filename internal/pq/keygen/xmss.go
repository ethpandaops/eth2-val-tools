package keygen

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync/atomic"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// xmssProgressStep is the number of keys between two progress lines.
	xmssProgressStep = 100
	// passwordBytes is the entropy of a keystore password.
	passwordBytes = 32
)

// xmssStage builds the leanXMSS key of every account of a config: it writes the
// public key to the key file, and the tree cache and the keystore when asked for.
type xmssStage struct {
	log    logrus.FieldLogger
	cfg    Config
	keys   *recordFile
	caches *recordFile // nil without Config.XMSSCache
}

// run builds the keys, Config.MaxParallel at a time. When ctx is cancelled it lets
// the keys in the making finish, starts no other and returns ctx.Err().
func (s *xmssStage) run(ctx context.Context) error {
	count := s.cfg.AccountMax - s.cfg.AccountMin

	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(s.cfg.MaxParallel)

	var done atomic.Uint64

	for account := s.cfg.AccountMin; account < s.cfg.AccountMax; account++ {
		if gctx.Err() != nil {
			break
		}

		g.Go(func() error {
			if err := gctx.Err(); err != nil {
				return err
			}

			if err := s.generate(account); err != nil {
				return fmt.Errorf("failed to build the leanXMSS key of account %d: %w", account, err)
			}

			if n := done.Add(1); n%xmssProgressStep == 0 || n == count {
				s.log.Infof("leanXMSS public key %d/%d", n, count)
			}

			return nil
		})
	}

	if err := g.Wait(); err != nil {
		return err
	}

	if done.Load() != count {
		// No key failed, so it was ctx that stopped the loop.
		return ctx.Err()
	}

	return nil
}

// generate builds and stores the key of one account.
func (s *xmssStage) generate(account uint64) error {
	accountSeed, err := erc8517.AccountSeed(s.cfg.Seed, s.cfg.ChainID, s.cfg.Role, account)
	if err != nil {
		return err
	}

	xmssSeed, err := erc8517.XMSSSeed(accountSeed)
	if err != nil {
		return err
	}

	var pubkey [pubkeySize]byte

	if s.caches != nil {
		var cache []byte

		if pubkey, cache, err = xmss.PublicKeyAndCache(xmssSeed, s.cfg.Leaves); err != nil {
			return err
		}

		if err := s.caches.Write(account, cache); err != nil {
			return err
		}
	} else if pubkey, err = xmss.PublicKey(xmssSeed, s.cfg.Leaves); err != nil {
		return err
	}

	if err := s.keys.WriteAt(account, 0, pubkey[:]); err != nil {
		return err
	}

	if !s.cfg.Keystores {
		return nil
	}

	path := erc8517.AccountPath(s.cfg.ChainID, s.cfg.Role, account)

	return writeKeystore(s.cfg.OutDir, accountSeed, pubkey, path)
}

// writeKeystore encrypts an account seed with a new random password and writes
// <outDir>/secrets/0x<pubkey> (the password) and then
// <outDir>/keys/0x<pubkey>/voting-keystore.json. An account that has its keystore
// file is left alone, so that the keystore and its password stay a pair across runs.
// The secrets directory must exist.
func writeKeystore(outDir string, accountSeed [32]byte, pubkey [pubkeySize]byte, path string) error {
	pubHex := "0x" + hex.EncodeToString(pubkey[:])
	keyDir := filepath.Join(outDir, keysDirName, pubHex)
	keyPath := filepath.Join(keyDir, keystoreName)

	if _, err := os.Stat(keyPath); err == nil {
		return nil
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}

	var entropy [passwordBytes]byte

	if _, err := rand.Read(entropy[:]); err != nil {
		return fmt.Errorf("failed to read random bytes for the keystore password: %w", err)
	}

	password := base64.URLEncoding.EncodeToString(entropy[:])

	keystore, err := erc8519.New(accountSeed, password, pubkey, path)
	if err != nil {
		return err
	}

	data, err := json.Marshal(keystore)
	if err != nil {
		return fmt.Errorf("failed to encode the keystore: %w", err)
	}

	if err := os.MkdirAll(keyDir, os.ModePerm); err != nil {
		return err
	}

	// The password first: a keystore never exists without it.
	secretPath := filepath.Join(outDir, secretsDirName, pubHex)
	if err := os.WriteFile(secretPath, []byte(password), 0o600); err != nil {
		return err
	}

	return os.WriteFile(keyPath, data, 0o644)
}
