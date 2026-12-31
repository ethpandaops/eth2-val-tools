package keygen

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
	"golang.org/x/sync/errgroup"
)

// exportKeystores writes the keystore of every account, MaxParallel at a time: the key
// derivation of a keystore's password takes tens of milliseconds of one core. It stops at
// the first error or when ctx is done.
func (cfg Config) exportKeystores(ctx context.Context, keys, caches, states *recordFile) error {
	g, gctx := errgroup.WithContext(ctx)
	g.SetLimit(cfg.MaxParallel)

	for account := cfg.AccountMin; account < cfg.AccountMax && gctx.Err() == nil; account++ {
		g.Go(func() error {
			if err := gctx.Err(); err != nil {
				return err
			}
			if err := cfg.exportKeystore(account, keys, caches, states); err != nil {
				return fmt.Errorf("export keystore of account %d: %w", account, err)
			}
			return nil
		})
	}

	if err := g.Wait(); err != nil {
		return err
	}
	return ctx.Err()
}

func (cfg Config) exportKeystore(account uint64, keys, caches, states *recordFile) error {
	record, err := keys.Read(account)
	if err != nil {
		return err
	}
	binding := erc8519.Binding{Pubkey: [pubkeySize]byte(record), ChainID: cfg.ChainID, Role: cfg.Role}
	if cfg.Role == erc8517.RoleValidator {
		binding.VRFRoot = (*vrf.Value)(record[pubkeySize:])
	}
	if err := setLifetimes(&binding, cfg.Leaves, cfg.VRFSlots); err != nil {
		return err
	}
	seeds, err := erc8517.Derive(cfg.Seed, cfg.ChainID, cfg.Role, account, cfg.Generation)
	if err != nil {
		return err
	}
	file, pwFile := keystorePaths(cfg.OutDir, binding.Pubkey)
	dir := filepath.Dir(file)
	_, err = os.Lstat(file)
	existing := err == nil
	if existing {
		if err := verifyKeystore(file, pwFile, seeds.Account, binding, cfg.AllowDevnetPruning); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	// Publish the keystore only after its caches have been checked against these roots.
	if err := os.MkdirAll(dir, os.ModePerm); err != nil {
		return err
	}
	if caches != nil {
		native, err := caches.Read(account)
		if err != nil {
			return err
		}
		tree, err := xmss.NewTree(seeds.XMSS, cfg.Leaves)
		if err != nil {
			return err
		}
		cache, err := tree.KeystoreCache(native, binding.Pubkey)
		if err != nil {
			return err
		}
		if err := publishFile(filepath.Join(dir, "voting-keystore.xmsscache"), cache, 0o644, true); err != nil {
			return err
		}
	}
	if states != nil {
		native, err := states.ReadAt(account, rootSize, vrf.CacheSize(cfg.VRFSlots))
		if err != nil {
			return err
		}
		cache, err := vrf.KeystoreCache(native, *binding.VRFRoot, *seeds.VRF, cfg.VRFSlots)
		if err != nil {
			return err
		}
		if err := publishFile(filepath.Join(dir, "voting-keystore.vrfcache"), cache, 0o644, true); err != nil {
			return err
		}
	}
	if existing {
		return nil
	}
	return writeKeystore(cfg.OutDir, seeds.Account, binding, seeds.Path, cfg.AllowDevnetPruning)
}

func keystorePaths(out string, pubkey [pubkeySize]byte) (file, password string) {
	name := "0x" + hex.EncodeToString(pubkey[:])
	return filepath.Join(out, keysDirName, name, keystoreName), filepath.Join(out, secretsDirName, name)
}

// verifyKeystore ties the authenticated fields to the independently derived account
// and to the exact key record that registration or a resumed export will use.
func verifyKeystore(file, passwordFile string, seed [32]byte, binding erc8519.Binding, allowDevnetPruning bool) error {
	//nolint:gosec // Paths are constructed from the chosen directory and the hex public key.
	data, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	//nolint:gosec // G304: see above.
	password, err := os.ReadFile(passwordFile)
	if err != nil {
		return err
	}
	opened, err := erc8519.Open(data, password, binding.ChainID, binding.Role, allowDevnetPruning)
	if err != nil {
		return fmt.Errorf("%s: %w", file, err)
	}
	if opened.XMSSLogLifetime != binding.XMSSLogLifetime || opened.VRFLogLifetime != binding.VRFLogLifetime {
		return errors.New("keystore log lifetimes do not match the key ranges")
	}
	if opened.AccountSeed != seed {
		return errors.New("keystore seed does not match the mnemonic account")
	}
	if opened.Pubkey != binding.Pubkey {
		return errors.New("public key does not match the keystore")
	}
	if binding.Role == erc8517.RoleValidator && (binding.VRFRoot == nil || *opened.VRFRoot != *binding.VRFRoot) {
		return errors.New("VRF root does not match the keystore")
	}
	return nil
}

func writeKeystore(out string, seed [32]byte, binding erc8519.Binding, path string, allowDevnetPruning bool) error {
	file, pwFile := keystorePaths(out, binding.Pubkey)
	dir := filepath.Dir(file)
	if _, err := os.Lstat(file); err == nil {
		return verifyKeystore(file, pwFile, seed, binding, allowDevnetPruning)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}

	var entropy [32]byte
	if _, err := rand.Read(entropy[:]); err != nil {
		return err
	}
	password := base64.URLEncoding.EncodeToString(entropy[:])
	if err := os.MkdirAll(dir, os.ModePerm); err != nil {
		return err
	}
	// Publish the password once. An interrupted or concurrent creator uses the same
	// password, so it can never leave a keystore paired with another password.
	if err := publishFile(pwFile, []byte(password), 0o600, false); errors.Is(err, os.ErrExist) {
		//nolint:gosec // The password file of this public key.
		saved, err := os.ReadFile(pwFile)
		if err != nil {
			return err
		}
		raw, err := base64.URLEncoding.DecodeString(string(saved))
		if err != nil || len(raw) != len(entropy) {
			return fmt.Errorf("unexpected orphan password in %s", pwFile)
		}
		password = string(saved)
	} else if err != nil {
		return err
	}
	ks, err := erc8519.New(seed, password, binding, path)
	if err != nil {
		return err
	}
	data, err := json.Marshal(ks)
	if err != nil {
		return err
	}
	if err := publishFile(file, data, 0o644, false); errors.Is(err, os.ErrExist) {
		return verifyKeystore(file, pwFile, seed, binding, allowDevnetPruning)
	} else if err != nil {
		return err
	}
	return nil
}

// Stage in the destination directory so readers only see complete files. Link
// creates immutable password/keystore files without replacing a concurrent writer.
func publishFile(path string, data []byte, mode os.FileMode, replace bool) error {
	temp := filepath.Join(filepath.Dir(path), ".keystore-"+rand.Text())
	//nolint:gosec // G304: stage beside the caller's output with exclusive creation.
	f, err := os.OpenFile(temp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(temp) }() // best effort after publication
	_, err = f.Write(data)
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	if replace {
		return os.Rename(temp, path)
	}
	return os.Link(temp, path)
}

func setLifetimes(binding *erc8519.Binding, leaves, slots pq.Range) error {
	var ok bool
	if binding.XMSSLogLifetime, ok = leaves.LogLifetime(); !ok {
		return fmt.Errorf("invalid ERC-8519 XMSS range %s", leaves)
	}
	if binding.Role == erc8517.RoleValidator {
		if binding.VRFLogLifetime, ok = slots.LogLifetime(); !ok {
			return fmt.Errorf("invalid ERC-8519 VRF range %s", slots)
		}
	}
	return nil
}
