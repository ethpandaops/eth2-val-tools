package keygen

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
)

// vrfProgressStep is the number of VRF keys between two progress lines.
const vrfProgressStep = 100

// vrfStage builds the VRF key of every account of a config: it writes the root and the
// cache of the key to the state file, and the root to the key file. An account whose
// state record has a root is not built again.
type vrfStage struct {
	log    logrus.FieldLogger
	cfg    Config
	keys   *recordFile
	states *recordFile
}

// run builds the keys, Config.MaxParallel at a time. When ctx is cancelled it lets the
// keys in the making finish, starts no other and returns ctx.Err().
func (s *vrfStage) run(ctx context.Context) error {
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
				return fmt.Errorf("failed to build the VRF key of account %d: %w", account, err)
			}

			if n := done.Add(1); n%vrfProgressStep == 0 || n == count {
				s.log.Infof("VRF key %d/%d", n, count)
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

// generate makes sure the state of an account is in the state file, building the key
// when it is not, and copies the root into the key record of the account.
func (s *vrfStage) generate(account uint64) error {
	state, err := s.states.Read(account)
	if err != nil {
		return err
	}

	root := [leanvrf.RootSize]byte(state[:leanvrf.RootSize])

	if root == [leanvrf.RootSize]byte{} {
		accountSeed, err := erc8517.AccountSeed(s.cfg.Seed, s.cfg.ChainID, s.cfg.Role, account)
		if err != nil {
			return err
		}

		vrfSeed, err := erc8517.VRFSeed(accountSeed)
		if err != nil {
			return err
		}

		var cache []byte

		if root, cache, err = leanvrf.RootAndCache(vrfSeed, s.cfg.VRFSlots); err != nil {
			return err
		}

		if root == [leanvrf.RootSize]byte{} {
			// A zero root marks an account without a key in both files.
			return fmt.Errorf("the VRF key of account %d has a zero root", account)
		}

		if err := s.states.Write(account, append(root[:], cache...)); err != nil {
			return err
		}
	}

	return s.keys.WriteAt(account, pubkeySize, root[:])
}
