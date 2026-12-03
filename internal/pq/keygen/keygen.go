// Package keygen generates the post-quantum keys of a range of ERC-8517 accounts: a
// leanXMSS public key per account, the VRF tree of every validator, and optionally
// leanXMSS tree caches and ERC-8519 keystores.
//
// The output is a set of files of fixed-size records indexed by account. A run can be
// stopped and started again: what is written is kept, and finished VRF trees and
// existing keystores are not made a second time.
package keygen

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// KeyRecordSize is the size of the record of an account in the key file: the leanXMSS
// public key followed by the VRF root, which is zero for accounts without a VRF tree.
const KeyRecordSize = 64

const (
	keyFileDomain = "leanxmss-erc8517-keys"

	keyFileExt   = ".bin"
	cacheFileExt = ".xmss"
	vrfFileExt   = ".vrf"

	keystoreName   = "voting-keystore.json"
	keysDirName    = "keys"
	secretsDirName = "secrets"

	// pubkeySize is the length of a leanXMSS public key and of a VRF root, and with
	// that the offset of the root in a key record.
	pubkeySize = 32
)

// Config says which keys to generate and where to write them.
type Config struct {
	// Seed is the BIP-39 seed the accounts are derived from.
	Seed []byte
	// ChainID is the chain level of the ERC-8517 account paths.
	ChainID uint64
	// Role is the role level of the ERC-8517 account paths.
	Role erc8517.Role
	// AccountMin is the first account, AccountMax the one after the last.
	AccountMin uint64
	AccountMax uint64
	// OutDir is the directory the files are written to.
	OutDir string
	// VRF asks for the VRF trees. Only validators have one.
	VRF bool
	// VRFDepth is the depth of the VRF trees; 0 selects vrf.TreeDepth.
	VRFDepth int
	// Keystores asks for an ERC-8519 keystore and a password file per account.
	Keystores bool
	// XMSSCache asks for the file of leanXMSS tree caches.
	XMSSCache bool
	// MaxParallel is the number of leanXMSS keys built at the same time.
	MaxParallel int
}

// Result names what a run produced.
type Result struct {
	// KeyFile is the path of the key file, <OutDir>/<FileBase>.bin.
	KeyFile string
}

// Generator generates the keys of one Config.
type Generator interface {
	// Run generates the keys. When ctx is cancelled it returns ctx.Err(); everything
	// written until then is kept, and another Run completes it.
	Run(ctx context.Context) (*Result, error)
}

type generator struct {
	log     logrus.FieldLogger
	cfg     Config
	hashers []vrf.Hasher
}

var _ Generator = (*generator)(nil)

// New validates cfg. hashers hash the VRF trees, one worker goroutine each; when
// empty and VRF trees are wanted, a CPU hasher is used. The generator closes none of them.
func New(log logrus.FieldLogger, cfg Config, hashers []vrf.Hasher) (Generator, error) {
	if !xmss.Supported {
		return nil, xmss.ErrUnsupported
	}

	cfg = cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	if slices.Contains(hashers, nil) {
		return nil, errors.New("a VRF hasher is nil")
	}

	return &generator{
		log:     log.WithField("package", "keygen"),
		cfg:     cfg,
		hashers: slices.Clone(hashers),
	}, nil
}

// FileBase is "<fingerprint>-<chain_id>-<role>", fingerprint = hex of the first 8
// bytes of sha256("leanxmss-erc8517-keys" | seed).
func FileBase(seed []byte, chainID uint64, role erc8517.Role) string {
	h := sha256.New()
	h.Write([]byte(keyFileDomain))
	h.Write(seed)

	return fmt.Sprintf("%s-%d-%s", hex.EncodeToString(h.Sum(nil)[:8]), chainID, role)
}

// withDefaults returns the config with its zero values replaced by their defaults and
// with its own copy of the seed.
func (c Config) withDefaults() Config {
	c.Seed = slices.Clone(c.Seed)

	if c.VRFDepth == 0 {
		c.VRFDepth = vrf.TreeDepth
	}

	return c
}

// validate checks a config that has its defaults.
func (c Config) validate() error {
	if c.AccountMax <= c.AccountMin {
		return fmt.Errorf("empty account range [%d, %d)", c.AccountMin, c.AccountMax)
	}

	if c.MaxParallel <= 0 {
		return fmt.Errorf("invalid max parallel %d: must be positive", c.MaxParallel)
	}

	if _, err := erc8517.AccountSeed(c.Seed, c.ChainID, c.Role, c.AccountMax-1); err != nil {
		return err
	}

	if c.VRFDepth < 1 || c.VRFDepth > vrf.TreeDepth {
		return fmt.Errorf("invalid VRF tree depth %d: must be between 1 and %d",
			c.VRFDepth, vrf.TreeDepth)
	}

	if c.OutDir == "" {
		return errors.New("no output directory")
	}

	return nil
}

// withVRF reports whether the accounts of the config get a VRF tree.
func (c Config) withVRF() bool {
	return c.VRF && c.Role == erc8517.RoleValidator
}

// Run implements Generator.
func (g *generator) Run(ctx context.Context) (res *Result, err error) {
	cfg := g.cfg

	if err := os.MkdirAll(filepath.Join(cfg.OutDir, secretsDirName), os.ModePerm); err != nil {
		return nil, fmt.Errorf("failed to create the secrets directory: %w", err)
	}

	base := filepath.Join(cfg.OutDir, FileBase(cfg.Seed, cfg.ChainID, cfg.Role))

	// A file that does not close may not have all its records: that fails the run.
	closeFile := func(f *recordFile) {
		if closeErr := f.Close(); closeErr != nil {
			res, err = nil, errors.Join(err, closeErr)
		}
	}

	keys, err := openRecordFile(base+keyFileExt, KeyRecordSize)
	if err != nil {
		return nil, err
	}
	defer closeFile(keys)

	keyStage := &xmssStage{log: g.log, cfg: cfg, keys: keys}

	if cfg.XMSSCache {
		keyStage.caches, err = openRecordFile(base+cacheFileExt, xmss.CacheSize)
		if err != nil {
			return nil, err
		}
		defer closeFile(keyStage.caches)
	}

	var treeStage *vrfStage

	if cfg.withVRF() {
		states, err := openRecordFile(base+vrfFileExt, vrf.StateRecordSize(cfg.VRFDepth))
		if err != nil {
			return nil, err
		}
		defer closeFile(states)

		hashers := g.hashers
		if len(hashers) == 0 {
			cpu := vrf.NewCPUHasher()
			defer func() {
				if closeErr := cpu.Close(); closeErr != nil {
					g.log.WithError(closeErr).Warn("failed to close the cpu hasher")
				}
			}()

			hashers = []vrf.Hasher{cpu}
		}

		treeStage = &vrfStage{log: g.log, cfg: cfg, hashers: hashers, keys: keys, states: states}
	}

	if err := runStages(ctx, keyStage, treeStage); err != nil {
		return nil, err
	}

	if err := keys.Grow(cfg.AccountMax); err != nil {
		return nil, fmt.Errorf("failed to grow the key file: %w", err)
	}

	return &Result{KeyFile: base + keyFileExt}, nil
}

// runStages builds the leanXMSS keys and hashes the VRF trees. Hashers that leave the
// CPU cores idle run next to the key stage; one that saturates them waits for it.
// treeStage is nil for accounts without a VRF tree.
func runStages(ctx context.Context, keyStage *xmssStage, treeStage *vrfStage) error {
	if treeStage == nil {
		return keyStage.run(ctx)
	}

	usesCPU := func(h vrf.Hasher) bool { return h.UsesCPU() }

	if slices.ContainsFunc(treeStage.hashers, usesCPU) {
		if err := keyStage.run(ctx); err != nil {
			return err
		}

		return treeStage.run(ctx)
	}

	g, gctx := errgroup.WithContext(ctx)

	g.Go(func() error { return keyStage.run(gctx) })
	g.Go(func() error { return treeStage.run(gctx) })

	return g.Wait()
}
