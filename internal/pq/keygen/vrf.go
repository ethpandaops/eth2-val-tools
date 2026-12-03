package keygen

import (
	"context"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

// vrfStage hashes the VRF tree of every account of a config: it writes the tree state
// to the state file and the root to the key file. An account whose state record has a
// root is not hashed again.
type vrfStage struct {
	log     logrus.FieldLogger
	cfg     Config
	hashers []vrf.Hasher // at least one
	keys    *recordFile
	states  *recordFile
}

// vrfProgress is what the hasher goroutines of one run count together.
type vrfProgress struct {
	begin  time.Time
	done   atomic.Uint64 // accounts that have their root in the key file
	hashed atomic.Uint64 // of those, the accounts whose tree was hashed in this run
}

// run hands the accounts out to one goroutine per hasher. The first error stops all
// of them; when ctx is cancelled the stage returns ctx.Err().
func (s *vrfStage) run(ctx context.Context) error {
	g, gctx := errgroup.WithContext(ctx)
	accounts := make(chan uint64)
	progress := &vrfProgress{begin: time.Now()}

	g.Go(func() error {
		defer close(accounts)

		for account := s.cfg.AccountMin; account < s.cfg.AccountMax; account++ {
			if err := gctx.Err(); err != nil {
				return err
			}

			select {
			case accounts <- account:
			case <-gctx.Done():
				return gctx.Err()
			}
		}

		return nil
	})

	for _, hasher := range s.hashers {
		g.Go(func() error {
			for account := range accounts {
				if err := gctx.Err(); err != nil {
					return err
				}

				if err := s.hashAccount(gctx, hasher, account, progress); err != nil {
					return err
				}
			}

			return nil
		})
	}

	return g.Wait()
}

// hashAccount makes sure the tree state of an account is in the state file, hashing
// the tree when it is not, and copies the root into the key record of the account.
func (s *vrfStage) hashAccount(
	ctx context.Context, hasher vrf.Hasher, account uint64, progress *vrfProgress,
) error {
	state, err := s.states.Read(account)
	if err != nil {
		return err
	}

	root := [pubkeySize]byte(state[:pubkeySize])
	hashed := root == [pubkeySize]byte{}

	if hashed {
		tree, err := s.hashTree(ctx, hasher, account)
		if err != nil {
			return err
		}

		if err := s.states.Write(account, tree.Record()); err != nil {
			return err
		}

		root = tree.Root
	}

	if err := s.keys.WriteAt(account, pubkeySize, root[:]); err != nil {
		return err
	}

	done := progress.done.Add(1)

	if hashed {
		// Wall time over trees hashed is the time the stage needs per tree with all
		// hashers together. The accounts left need it at most: trees that were hashed
		// in an earlier run are only read.
		perTree := time.Since(progress.begin) / time.Duration(progress.hashed.Add(1))
		left := s.cfg.AccountMax - s.cfg.AccountMin - min(done, s.cfg.AccountMax-s.cfg.AccountMin)

		s.log.Infof(
			"VRF tree of account %d: root 0x%x, %s per tree, at most %s left for %d accounts",
			account, root, perTree.Round(10*time.Millisecond),
			(perTree * time.Duration(left)).Round(time.Second), left)
	}

	return nil
}

// hashTree hashes the tree of an account on a hasher.
func (s *vrfStage) hashTree(ctx context.Context, hasher vrf.Hasher, account uint64) (vrf.State, error) {
	accountSeed, err := erc8517.AccountSeed(s.cfg.Seed, s.cfg.ChainID, s.cfg.Role, account)
	if err != nil {
		return vrf.State{}, fmt.Errorf("failed to derive the seed of account %d: %w", account, err)
	}

	vrfSeed, err := erc8517.VRFSeed(accountSeed)
	if err != nil {
		return vrf.State{}, fmt.Errorf("failed to derive the VRF seed of account %d: %w", account, err)
	}

	tree, err := hasher.TreeState(ctx, vrfSeed, s.cfg.VRFDepth)
	if err != nil {
		// A tree that was given up because the run stops did not fail.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return vrf.State{}, ctxErr
		}

		return vrf.State{}, fmt.Errorf("failed to hash the VRF tree of account %d on %s: %w",
			account, hasher.Name(), err)
	}

	if tree.Root == [pubkeySize]byte{} {
		// A zero root marks an account without a tree in both files.
		return vrf.State{}, fmt.Errorf("the VRF tree of account %d has a zero root on %s",
			account, hasher.Name())
	}

	return tree, nil
}
