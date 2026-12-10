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
	// cacheTailSize is the number of bytes at the end of a tree cache record that are
	// read to tell whether the record was written: its last node.
	cacheTailSize = 18
)

// xmssStage builds the leanXMSS key of every account of a config: it writes the
// public key to the key file, and the tree cache and the keystore when asked for. An
// account that has its public key, and its tree cache when asked for, is not built
// again.
type xmssStage struct {
	log    logrus.FieldLogger
	cfg    Config
	keys   *recordFile
	caches *recordFile // nil without Config.XMSSCache
}

// run builds the keys, Config.MaxParallel at a time. When ctx is cancelled it starts no
// other key and returns ctx.Err() at once. The keys in the making are given up: leanVM
// builds a key in one call that cannot be stopped, which takes hours for the full
// range, so their goroutines end with their builds or with the process.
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

			if err := s.generate(gctx, account); err != nil {
				if ctxErr := gctx.Err(); ctxErr != nil {
					return ctxErr
				}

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

// builtKey is a leanXMSS key on its way from the goroutine that builds it.
type builtKey struct {
	pubkey [pubkeySize]byte
	cache  []byte // nil when no cache was asked for
	err    error
}

// build builds the key of an xmss seed, with its tree cache when withCache is set. It
// returns ctx.Err() as soon as ctx is cancelled and gives the build up.
func (s *xmssStage) build(ctx context.Context, xmssSeed [32]byte, withCache bool) builtKey {
	// Buffered: the build is not kept waiting for a caller that gave it up.
	built := make(chan builtKey, 1)

	go func() {
		var key builtKey

		if withCache {
			key.pubkey, key.cache, key.err = xmss.PublicKeyAndCache(xmssSeed, s.cfg.Leaves)
		} else {
			key.pubkey, key.err = xmss.PublicKey(xmssSeed, s.cfg.Leaves)
		}

		built <- key
	}()

	select {
	case key := <-built:
		return key
	case <-ctx.Done():
		return builtKey{err: ctx.Err()}
	}
}

// stored returns the public key of an account that an earlier run built, and whether
// there is one: the key record has a public key and, when caches are asked for, the
// cache record has its last node.
func (s *xmssStage) stored(account uint64) (pubkey [pubkeySize]byte, ok bool, err error) {
	record, err := s.keys.ReadAt(account, 0, pubkeySize)
	if err != nil {
		return pubkey, false, err
	}

	pubkey = [pubkeySize]byte(record)
	if pubkey == [pubkeySize]byte{} {
		return pubkey, false, nil
	}

	if s.caches == nil {
		return pubkey, true, nil
	}

	size := xmss.CacheSize(s.cfg.Leaves)

	node, err := s.caches.ReadAt(account, size-cacheTailSize, cacheTailSize)
	if err != nil {
		return pubkey, false, err
	}

	return pubkey, !isZero(node), nil
}

// isZero reports whether all bytes of data are zero.
func isZero(data []byte) bool {
	for _, b := range data {
		if b != 0 {
			return false
		}
	}

	return true
}

// generate makes sure the key of one account is stored, building it when it is not,
// and writes its keystore.
func (s *xmssStage) generate(ctx context.Context, account uint64) error {
	accountSeed, err := erc8517.AccountSeed(s.cfg.Seed, s.cfg.ChainID, s.cfg.Role, account)
	if err != nil {
		return err
	}

	pubkey, ok, err := s.stored(account)
	if err != nil {
		return err
	}

	if !ok {
		xmssSeed, err := erc8517.XMSSSeed(accountSeed)
		if err != nil {
			return err
		}

		key := s.build(ctx, xmssSeed, s.caches != nil)
		if key.err != nil {
			return key.err
		}

		// The cache first: an account that has its public key is complete.
		if s.caches != nil {
			if err := s.caches.Write(account, key.cache); err != nil {
				return err
			}
		}

		pubkey = key.pubkey

		if pubkey == [pubkeySize]byte{} {
			// A zero public key marks an account without a key in the key file.
			return errors.New("the leanXMSS key has a zero public key")
		}

		if err := s.keys.WriteAt(account, 0, pubkey[:]); err != nil {
			return err
		}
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
func writeKeystore(
	outDir string, accountSeed [32]byte, pubkey [pubkeySize]byte, path string,
) error {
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
