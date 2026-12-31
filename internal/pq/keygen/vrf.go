package keygen

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

// vrfStage hashes the VRF key of every account of a config: it writes the root and the
// cache of the key to the state file, and the root to the key file. An account whose
// state record has a root is not hashed again.
type vrfStage struct {
	log     logrus.FieldLogger
	cfg     Config
	hashers []vrf.Hasher // at least one
	keys    *recordFile
	states  *recordFile
}

// vrfProgress is what the hasher goroutines of one run count together.
type vrfProgress struct {
	begin time.Time

	// mu makes counting an account and logging it one step, so that the progress
	// lines of several hashers come in the order of their counts.
	mu     sync.Mutex
	done   uint64 // accounts that have their root in the key file
	hashed uint64 // of those, the accounts whose key was hashed in this run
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

	if err := g.Wait(); err != nil {
		return err
	}
	// The last hash may have finished after cancellation with no more work to dispatch.
	return ctx.Err()
}

// hashAccount makes sure the state of an account is in the state file, hashing the key
// when it is not, and copies the root into the key record of the account.
func (s *vrfStage) hashAccount(
	ctx context.Context, hasher vrf.Hasher, account uint64, progress *vrfProgress,
) error {
	stored, err := s.states.ReadAt(account, 0, rootSize)
	if err != nil {
		return err
	}

	root := [rootSize]byte(stored)
	hashed := root == [rootSize]byte{}

	if hashed {
		key, err := s.hashKey(ctx, hasher, account)
		if err != nil {
			return err
		}

		// The cache first: a record that has its root is complete.
		if err := s.states.WriteAt(account, rootSize, key.Cache); err != nil {
			return err
		}

		if err := s.states.WriteAt(account, 0, key.Root[:]); err != nil {
			return err
		}

		root = key.Root
	}

	if err := s.keys.WriteAt(account, pubkeySize, root[:]); err != nil {
		return err
	}

	progress.mu.Lock()
	defer progress.mu.Unlock()

	progress.done++

	if hashed {
		progress.hashed++

		// Wall time over keys hashed is the time the stage needs per key with all
		// hashers together. The accounts left need it at most: keys that were hashed
		// in an earlier run are only read.
		perKey := time.Since(progress.begin) / time.Duration(progress.hashed)
		left := s.cfg.AccountMax - s.cfg.AccountMin -
			min(progress.done, s.cfg.AccountMax-s.cfg.AccountMin)

		s.log.Infof(
			"VRF key of account %d: root 0x%x, %s per key, at most %s left for %d accounts",
			account, root, perKey.Round(10*time.Millisecond),
			(perKey * time.Duration(left)).Round(time.Second), left)
	}

	return nil
}

// hashKey hashes the key of an account on a hasher.
func (s *vrfStage) hashKey(ctx context.Context, hasher vrf.Hasher, account uint64) (vrf.Key, error) {
	accountSeed, err := erc8517.AccountSeed(s.cfg.Seed, s.cfg.ChainID, s.cfg.Role, account, s.cfg.Generation)
	if err != nil {
		return vrf.Key{}, fmt.Errorf("failed to derive the seed of account %d: %w", account, err)
	}

	vrfSeed, err := erc8517.VRFSeed(accountSeed)
	if err != nil {
		return vrf.Key{}, fmt.Errorf("failed to derive the VRF seed of account %d: %w", account, err)
	}

	key, err := hasher.Key(ctx, vrfSeed, s.cfg.VRFSlots)
	if err != nil {
		// A key that was given up because the run stops did not fail.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return vrf.Key{}, ctxErr
		}

		return vrf.Key{}, fmt.Errorf("failed to hash the VRF key of account %d on %s: %w",
			account, hasher.Name(), err)
	}

	if key.Root == [rootSize]byte{} {
		// A zero root marks an account without a key in both files.
		return vrf.Key{}, fmt.Errorf("the VRF key of account %d has a zero root on %s",
			account, hasher.Name())
	}

	if want := vrf.CacheSize(s.cfg.VRFSlots); len(key.Cache) != want {
		return vrf.Key{}, fmt.Errorf("the VRF cache of account %d has %d bytes on %s, want %d",
			account, len(key.Cache), hasher.Name(), want)
	}

	return key, nil
}
