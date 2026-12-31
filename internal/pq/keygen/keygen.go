// Package keygen generates the post-quantum keys of a range of ERC-8517 accounts: a
// leanXMSS public key per account, the VRF key of every validator, and optionally
// leanXMSS tree caches and ERC-8519 keystores.
//
// The keys are built over a range of leanXMSS leaves and a range of VRF slots, which
// decide the public keys and the VRF roots: see the pq package.
//
// The output is a set of files of fixed-size records indexed by account, and a
// parameters file that names the ranges. A run can be stopped and started again with the
// same ranges: what is written is kept, and finished keys and existing keystores are not
// made a second time.
package keygen

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// KeyRecordSize is the size of the record of an account in the key file: the leanXMSS
// public key followed by the VRF root, which is zero for accounts without a VRF key.
const KeyRecordSize = xmss.PublicKeySize + vrf.ValueSize

const (
	keyFileDomain = "leanxmss-erc8517-keys"

	keyFileExt    = ".bin"
	cacheFileExt  = ".xmss"
	vrfFileExt    = ".vrf"
	paramsFileExt = ".json"

	keystoreName   = "voting-keystore.json"
	keysDirName    = "keys"
	secretsDirName = "secrets"

	// pubkeySize is the length of a leanXMSS public key, and with that the offset of
	// the VRF root in a key record.
	pubkeySize = xmss.PublicKeySize
	// rootSize is the length of a VRF root, which a VRF state record starts with.
	rootSize = vrf.ValueSize

	// LeanVM is the release of leanVM whose keys the files hold, as the parameters
	// file names it.
	LeanVM = "0.27"
	// leanVMUnnamed is the release of the keys of a parameters file that names none.
	leanVMUnnamed = "0.23"
)

// Params is the content of the parameters file, <FileBase>.json: the release of leanVM
// and the ranges the keys of the other files were built over. A key is only the same key
// over the same range.
type Params struct {
	// Generation is required even at zero to distinguish pre-generation records.
	Generation *uint64 `json:"generation"`
	// PrunedKeystores records that registration must load a verified devnet keystore.
	PrunedKeystores bool `json:"pruned_keystores,omitempty"`
	// LeanVM is the release of leanVM the keys are those of.
	LeanVM string `json:"leanvm"`
	// XMSSLeaves is the range of leaves of the leanXMSS keys, as pq.Range.String.
	XMSSLeaves string `json:"xmss_leaves"`
	// VRFSlots is the range of slots of the VRF keys, empty for accounts without one.
	VRFSlots string `json:"vrf_slots,omitempty"`
}

// Config says which keys to generate and where to write them.
type Config struct {
	// Seed is the BIP-39 seed the accounts are derived from.
	Seed []byte
	// ChainID is the chain level of the ERC-8517 account paths.
	ChainID uint64
	// Generation is the final hardened child after the account index.
	Generation uint64
	// AllowDevnetPruning enables ERC-8519 keystores with shorter tree lifetimes.
	AllowDevnetPruning bool
	// Role is the role level of the ERC-8517 account paths.
	Role erc8517.Role
	// AccountMin is the first account, AccountMax the one after the last.
	AccountMin uint64
	AccountMax uint64
	// OutDir is the directory the files are written to.
	OutDir string
	// Leaves is the range of leaves the leanXMSS keys are built over.
	Leaves pq.Range
	// VRF asks for the VRF keys. Only validators have one.
	VRF bool
	// VRFSlots is the range of slots the VRF keys are built over.
	VRFSlots pq.Range
	// Keystores asks for an ERC-8519 keystore and a password file per account.
	Keystores bool
	// XMSSCache asks for the file of leanXMSS tree caches.
	XMSSCache bool
	// MaxParallel is the number of leanXMSS keys built, and of keystores written, at the
	// same time.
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
	log      logrus.FieldLogger
	cfg      Config
	hashers  []vrf.Hasher
	builders []xmss.Builder
}

var _ Generator = (*generator)(nil)

// New validates cfg. hashers hash the VRF keys, one worker goroutine each; when
// empty and VRF keys are wanted, a CPU hasher is used. builders hash the leanXMSS keys,
// on GPUs; when empty, leanVM builds them on the CPU. The generator closes none of them.
func New(
	log logrus.FieldLogger, cfg Config, hashers []vrf.Hasher, builders []xmss.Builder,
) (Generator, error) {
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

	if slices.Contains(builders, nil) {
		return nil, errors.New("a leanXMSS builder is nil")
	}

	return &generator{
		log:      log.WithField("package", "keygen"),
		cfg:      cfg,
		hashers:  slices.Clone(hashers),
		builders: slices.Clone(builders),
	}, nil
}

// FileBase is "<fingerprint>-<chain_id>-<role>-g<generation>", fingerprint = hex of the first 8
// bytes of sha256("leanxmss-erc8517-keys" | seed).
func FileBase(seed []byte, chainID uint64, role erc8517.Role, generation uint64) string {
	h := sha256.New()
	h.Write([]byte(keyFileDomain))
	h.Write(seed)

	return fmt.Sprintf("%s-%d-%s-g%d", hex.EncodeToString(h.Sum(nil)[:8]), chainID, role, generation)
}

// withDefaults returns the config with its own copy of the seed.
func (c Config) withDefaults() Config {
	c.Seed = slices.Clone(c.Seed)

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

	if _, err := erc8517.AccountSeed(c.Seed, c.ChainID, c.Role, c.AccountMax-1, c.Generation); err != nil {
		return err
	}

	if _, err := c.Leaves.XMSSLogLifetime(); err != nil {
		return fmt.Errorf("invalid leanXMSS leaves: %w", err)
	}

	if c.withVRF() {
		if err := c.VRFSlots.Validate(); err != nil {
			return fmt.Errorf("invalid VRF slots: %w", err)
		}
	}

	if c.Keystores && !c.CanWriteKeystores() {
		return errors.New("ERC-8519 keystores require full trees or zero-based power-of-two ranges with devnet pruning enabled " +
			"(--devnet-pruning or an explicit log lifetime below 32). Validator keystores also require --vrf")
	}
	if c.OutDir == "" {
		return errors.New("no output directory")
	}

	return nil
}

// params is the content of the parameters file of the config.
func (c Config) params() Params {
	p := Params{Generation: &c.Generation, LeanVM: LeanVM, XMSSLeaves: c.Leaves.String()}

	if c.withVRF() {
		p.VRFSlots = c.VRFSlots.String()
	}
	p.PrunedKeystores = c.Keystores && (!c.Leaves.Full() || (c.withVRF() && !c.VRFSlots.Full()))

	return p
}

// CanWriteKeystores reports whether these ranges produce the keys of ERC-8519.
func (c Config) CanWriteKeystores() bool {
	_, xmssOK := c.Leaves.LogLifetime()
	if !xmssOK || (!c.Leaves.Full() && !c.AllowDevnetPruning) {
		return false
	}
	if c.Role == erc8517.RoleBuilder {
		return true
	}
	_, vrfOK := c.VRFSlots.LogLifetime()
	return c.withVRF() && vrfOK && (c.VRFSlots.Full() || c.AllowDevnetPruning)
}

// withVRF reports whether the accounts of the config get a VRF key.
func (c Config) withVRF() bool {
	return c.VRF && c.Role == erc8517.RoleValidator
}

// Run implements Generator.
func (g *generator) Run(ctx context.Context) (res *Result, err error) {
	cfg := g.cfg

	if err := os.MkdirAll(filepath.Join(cfg.OutDir, secretsDirName), os.ModePerm); err != nil {
		return nil, fmt.Errorf("failed to create the secrets directory: %w", err)
	}

	base := filepath.Join(cfg.OutDir, FileBase(cfg.Seed, cfg.ChainID, cfg.Role, cfg.Generation))

	// A file that does not close may not have all its records: that fails the run.
	closeFile := func(f *recordFile) {
		if closeErr := f.Close(); closeErr != nil {
			res, err = nil, errors.Join(err, closeErr)
		}
	}

	if err := writeParams(base, cfg.params()); err != nil {
		return nil, err
	}

	keys, err := openRecordFile(base+keyFileExt, KeyRecordSize)
	if err != nil {
		return nil, err
	}
	defer closeFile(keys)

	keyStage := &xmssStage{
		log: g.log, cfg: cfg, keys: keys, builders: g.builders, journalNodes: journalNodes,
	}

	if cfg.XMSSCache {
		keyStage.caches, err = openRecordFile(base+cacheFileExt, xmss.CacheSize(cfg.Leaves))
		if err != nil {
			return nil, err
		}
		defer closeFile(keyStage.caches)
	}

	var treeStage *vrfStage

	if cfg.withVRF() {
		states, err := openRecordFile(base+vrfFileExt, rootSize+vrf.CacheSize(cfg.VRFSlots))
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

	if cfg.Keystores {
		var states *recordFile
		if treeStage != nil {
			states = treeStage.states
		}
		if err := cfg.exportKeystores(ctx, keys, keyStage.caches, states); err != nil {
			return nil, err
		}
	}
	return &Result{KeyFile: base + keyFileExt}, nil
}

// writeParams writes the parameters file of the key files at base, or checks the one of
// an earlier run: keys built over other ranges are other keys, and do not complete its
// files. Key files of another release of leanVM, and key files without a parameters file,
// which an earlier version of this tool wrote, have other records: they are not
// completed either.
func writeParams(base string, params Params) error {
	path := base + paramsFileExt

	//nolint:gosec // G304: the path is the output file the caller asked for.
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		for _, ext := range []string{keyFileExt, cacheFileExt, vrfFileExt} {
			if _, statErr := os.Stat(base + ext); statErr == nil {
				return fmt.Errorf("%s is there without %s: its keys are not those of leanVM %s, "+
					"written by an earlier version of this tool, use another output directory",
					base+ext, path, LeanVM)
			} else if !errors.Is(statErr, os.ErrNotExist) {
				return statErr
			}
		}

		if err = publishParams(path, params, false); !errors.Is(err, os.ErrExist) {
			return err
		}
		// Another creator published its ranges first. Verify them before hashing.
		//nolint:gosec // G304: same output file as above.
		data, err = os.ReadFile(path)
	}

	if err != nil {
		return err
	}

	var existing Params

	if err := json.Unmarshal(data, &existing); err != nil {
		return fmt.Errorf("failed to decode %s: %w", path, err)
	}

	if err := checkLeanVM(path, existing); err != nil {
		return err
	}

	if err := existing.checkGeneration(*params.Generation); err != nil {
		return err
	}
	if existing.XMSSLeaves != params.XMSSLeaves || existing.VRFSlots != params.VRFSlots {
		return fmt.Errorf(
			"%s has leanXMSS leaves %q and VRF slots %q, this run has %q and %q: "+
				"use a fresh generation when changing tree ranges",
			path, existing.XMSSLeaves, existing.VRFSlots, params.XMSSLeaves, params.VRFSlots)
	}

	if params.PrunedKeystores && !existing.PrunedKeystores {
		return publishParams(path, params, true)
	}

	return nil
}

func publishParams(path string, params Params, replace bool) error {
	data, err := json.Marshal(params)
	if err != nil {
		return fmt.Errorf("failed to encode the parameters: %w", err)
	}
	return publishFile(path, append(data, '\n'), 0o644, replace)
}

func (p Params) checkGeneration(want uint64) error {
	if p.Generation == nil {
		return errors.New("key parameters predate ERC-8517 generations; regenerate the keys")
	}
	if *p.Generation != want {
		return fmt.Errorf("stored generation %d differs from requested generation %d", *p.Generation, want)
	}
	return nil
}

// checkLeanVM fails unless the parameters file at path, with params, is of the keys of
// LeanVM.
func checkLeanVM(path string, params Params) error {
	// The public keys and cache format for supported lifetimes are identical in these releases.
	switch params.LeanVM {
	case "0.25", "0.26", LeanVM:
		return nil
	}

	release := params.LeanVM
	if release == "" {
		release = leanVMUnnamed
	}

	return fmt.Errorf("%s is of keys of leanVM %s, which are not those of leanVM %s: "+
		"make the keys again in another output directory", path, release, LeanVM)
}

// runStages builds the leanXMSS keys and hashes the VRF keys. Hashers that leave the
// CPU cores idle run next to the key stage; one that saturates them waits for it.
// treeStage is nil for accounts without a VRF key.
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
