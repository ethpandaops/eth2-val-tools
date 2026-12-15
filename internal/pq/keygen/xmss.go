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

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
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
	cacheTailSize = xmss.NodeSize
	// cacheHeaderSize is the number of bytes a tree cache record starts with before
	// its nodes: the range of the key.
	cacheHeaderSize = 8
	// smallKeysPerBuilder is the number of keys a builder hashes at a time when a key
	// is one job of a GPU: the GPU hashes one while the CPU checks the others.
	smallKeysPerBuilder = 4
	// journalNodes is the number of nodes of the tree cache of a key from which on a
	// key that is hashed on a GPU is continued after a stop: a key of more than one
	// job. A smaller key is hashed again in less time than its nodes take to commit.
	journalNodes = gpu.MaxXMSSNodes + 1
	// buildProgressStep is the share of a key, in percent, between two progress lines
	// of a key of many jobs.
	buildProgressStep = 10
)

// xmssStage builds the leanXMSS key of every account of a config: it writes the
// public key to the key file, and the tree cache and the keystore when asked for. An
// account that has its public key, and its tree cache when asked for, is not built
// again.
//
// Without builders the keys are built by leanVM on the CPU, each in one call. With
// builders, GPUs, the nodes of the cache of a key are hashed in jobs and written to the
// tree cache as they come: a key of many jobs that was stopped is continued where it
// stopped, see journal.
type xmssStage struct {
	log      logrus.FieldLogger
	cfg      Config
	keys     *recordFile
	caches   *recordFile    // nil without Config.XMSSCache
	builders []xmss.Builder // none: leanVM builds the keys
	// journalNodes is the number of nodes of the tree cache of a key from which on
	// the key is continued after a stop.
	journalNodes int
}

// run builds the keys.
func (s *xmssStage) run(ctx context.Context) error {
	if len(s.builders) > 0 {
		return s.runBuilders(ctx)
	}

	return s.runLeanVM(ctx)
}

// runBuilders hands the accounts out to the builders, a few goroutines per builder
// when a key is a single job and one when it is many. The first error stops all of
// them; when ctx is cancelled the stage returns ctx.Err().
func (s *xmssStage) runBuilders(ctx context.Context) error {
	count := s.cfg.AccountMax - s.cfg.AccountMin
	perBuilder := 1

	if _, nodes := xmss.CacheNodes(s.cfg.Leaves); nodes <= gpu.MaxXMSSNodes {
		perBuilder = smallKeysPerBuilder
	}

	g, gctx := errgroup.WithContext(ctx)
	accounts := make(chan uint64)

	g.Go(func() error {
		defer close(accounts)

		for account := s.cfg.AccountMin; account < s.cfg.AccountMax; account++ {
			select {
			case accounts <- account:
			case <-gctx.Done():
				return gctx.Err()
			}
		}

		return nil
	})

	var done atomic.Uint64

	for _, builder := range s.builders {
		for range perBuilder {
			g.Go(func() error {
				for account := range accounts {
					if err := gctx.Err(); err != nil {
						return err
					}

					if err := s.generateOn(gctx, builder, account); err != nil {
						if ctxErr := gctx.Err(); ctxErr != nil {
							return ctxErr
						}

						return fmt.Errorf("failed to build the leanXMSS key of account %d on %s: %w",
							account, builder.Name(), err)
					}

					if n := done.Add(1); n%xmssProgressStep == 0 || n == count || perBuilder == 1 {
						s.log.Infof("leanXMSS public key %d/%d", n, count)
					}
				}

				return nil
			})
		}
	}

	return g.Wait()
}

// generateOn makes sure the key of one account is stored, hashing it on builder when
// it is not, and writes its keystore.
func (s *xmssStage) generateOn(ctx context.Context, builder xmss.Builder, account uint64) error {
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

		key, err := s.buildOn(ctx, builder, xmssSeed, account)
		if err != nil {
			return err
		}

		pubkey = key.PublicKey

		if pubkey == [pubkeySize]byte{} {
			// A zero public key marks an account without a key in the key file.
			return errors.New("the leanXMSS key has a zero public key")
		}

		// The range of the cache after its nodes, and the public key last: an account
		// that has its public key is complete.
		if s.caches != nil {
			if err := s.caches.WriteAt(account, 0, key.Cache[:cacheHeaderSize]); err != nil {
				return err
			}
		}

		if err := s.keys.WriteAt(account, 0, pubkey[:]); err != nil {
			return err
		}

		// The public key is committed before the journal goes: a key that took long is
		// either done or continued, whenever the run ends.
		if s.journaled() {
			if err := errors.Join(s.caches.Sync(), s.keys.Sync()); err != nil {
				return err
			}
		}
	}

	// The journal is of no use once the key is done.
	if s.journaled() {
		if err := removeJournal(journalPath(s.caches, account)); err != nil {
			return err
		}
	}

	if !s.cfg.Keystores {
		return nil
	}

	path := erc8517.AccountPath(s.cfg.ChainID, s.cfg.Role, account)

	return writeKeystore(s.cfg.OutDir, accountSeed, pubkey, path)
}

// journaled reports whether the keys of the stage are continued after a stop: keys of
// many jobs, with a tree cache to continue from.
func (s *xmssStage) journaled() bool {
	_, count := xmss.CacheNodes(s.cfg.Leaves)

	return s.caches != nil && count >= s.journalNodes
}

// buildOn hashes the nodes of the cache of the key of an xmss seed on builder and the
// levels above them. The nodes are written to the tree cache of the account as they
// come. Those of a key of many jobs are committed and named in the journal of the
// account, and the runs an earlier run left there are not hashed again.
func (s *xmssStage) buildOn(
	ctx context.Context, builder xmss.Builder, xmssSeed [32]byte, account uint64,
) (key xmss.Key, err error) {
	tree, err := xmss.NewTree(xmssSeed, s.cfg.Leaves)
	if err != nil {
		return xmss.Key{}, err
	}

	first, count := tree.CacheNodes()
	nodes := make([]xmss.Node, count)
	have := make([]bool, count)

	var log *journal

	if s.journaled() {
		if log, err = openJournal(journalPath(s.caches, account)); err != nil {
			return xmss.Key{}, err
		}

		defer func() {
			err = errors.Join(err, log.close())
		}()

		stored, err := s.caches.ReadAt(account, cacheHeaderSize, count*xmss.NodeSize)
		if err != nil {
			return xmss.Key{}, err
		}

		if have, err = log.load(first, stored, nodes); err != nil {
			return xmss.Key{}, err
		}
	}

	hashed := 0

	for _, ok := range have {
		if ok {
			hashed++
		}
	}

	progress := 100 * hashed / count

	if hashed > 0 {
		s.log.Infof("leanXMSS key of account %d: continued at %d%%, %d of %d nodes are stored",
			account, progress, hashed, count)
	}

	emit := func(at uint32, run []xmss.Node) error {
		copy(nodes[at-first:], run)

		if s.caches != nil {
			offset := cacheHeaderSize + int(at-first)*xmss.NodeSize
			if err := s.caches.WriteAt(account, offset, nodeBytes(run)); err != nil {
				return err
			}
		}

		if log != nil {
			// The nodes are committed before the journal names them.
			if err := s.caches.Sync(); err != nil {
				return err
			}

			if err := log.add(at, run); err != nil {
				return err
			}
		}

		hashed += len(run)

		if now := 100 * hashed / count; now/buildProgressStep > progress/buildProgressStep && now < 100 {
			s.log.Infof("leanXMSS key of account %d: %d%%", account, now)
		}

		progress = 100 * hashed / count

		return nil
	}

	// The runs of nodes that are not stored.
	for start := 0; start < count; {
		if have[start] {
			start++

			continue
		}

		end := start + 1
		for end < count && !have[end] {
			end++
		}

		if err := builder.Nodes(ctx, tree, first+uint32(start), end-start, emit); err != nil {
			return xmss.Key{}, err
		}

		start = end
	}

	return tree.Key(nodes)
}

// runLeanVM builds the keys with leanVM, Config.MaxParallel at a time. When ctx is cancelled it starts no
// other key and returns ctx.Err() at once. The keys in the making are given up: leanVM
// builds a key in one call that cannot be stopped, which takes hours for the full
// range, so their goroutines end with their builds or with the process.
func (s *xmssStage) runLeanVM(ctx context.Context) error {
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
