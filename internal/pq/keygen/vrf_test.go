package keygen

import (
	"bytes"
	"context"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

// vrfStageRun is one run of the VRF stage on the files of a directory.
type vrfStageRun struct {
	dir     string
	min     uint64
	max     uint64
	depth   int
	hashers []vrf.Hasher
}

func (r vrfStageRun) keyPath() string {
	return filepath.Join(r.dir, "keys.bin")
}

func (r vrfStageRun) statePath() string {
	return filepath.Join(r.dir, "states.vrf")
}

// run runs the stage as Generator.Run does, without the leanXMSS stage, and returns
// what it logged.
func (r vrfStageRun) run(ctx context.Context, t *testing.T) (*logrustest.Hook, error) {
	t.Helper()

	depth := r.depth
	if depth == 0 {
		depth = testDepth
	}

	keys, err := openRecordFile(r.keyPath(), KeyRecordSize)
	require.NoError(t, err)

	states, err := openRecordFile(r.statePath(), vrf.StateRecordSize(depth))
	require.NoError(t, err)

	log, hook := logrustest.NewNullLogger()

	stage := &vrfStage{
		log: log,
		cfg: Config{
			Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator,
			AccountMin: r.min, AccountMax: r.max, VRFDepth: depth,
		},
		hashers: r.hashers,
		keys:    keys,
		states:  states,
	}

	runErr := stage.run(ctx)

	require.NoError(t, keys.Close())
	require.NoError(t, states.Close())

	return hook, runErr
}

func (r vrfStageRun) files(t *testing.T) (keys, states []byte) {
	t.Helper()

	return readFile(t, r.keyPath()), readFile(t, r.statePath())
}

// accountState hashes the tree of a validator account of the test seed on the CPU.
func accountState(t *testing.T, account uint64, depth int) vrf.State {
	t.Helper()

	seeds, err := erc8517.Derive(testSeed(), 1, erc8517.RoleValidator, account)
	require.NoError(t, err)
	require.NotNil(t, seeds.VRF)

	state, err := vrf.ComputeState(context.Background(), *seeds.VRF, depth)
	require.NoError(t, err)

	return state
}

func TestVRFStage(t *testing.T) {
	ctx := context.Background()
	stage := vrfStageRun{dir: t.TempDir(), min: 0, max: 3, hashers: []vrf.Hasher{vrf.NewCPUHasher()}}

	// The stage writes the second half of a key record and leaves the first half,
	// the leanXMSS public key, to the other stage.
	pubkeys := bytes.Repeat([]byte{0xa5}, 3*KeyRecordSize)
	require.NoError(t, os.WriteFile(stage.keyPath(), pubkeys, 0o644))

	hook, err := stage.run(ctx, t)
	require.NoError(t, err)

	keys, states := stage.files(t)

	require.Len(t, keys, 3*KeyRecordSize)
	require.Len(t, states, 3*testStateSize)

	t.Run("pinned root of account 0", func(t *testing.T) {
		root, err := vrf.Node(ctx, mustHex32(t, testVRFSeed), testDepth, 0)
		require.NoError(t, err)

		assert.Equal(t, root[:], keys[32:64])
		assert.Equal(t, root[:], states[:32])
		assert.Equal(t, testVRFRoot, hex.EncodeToString(root[:]))
	})

	for account := range uint64(3) {
		t.Run(fmt.Sprintf("account %d", account), func(t *testing.T) {
			want := accountState(t, account, testDepth)
			key := keys[account*KeyRecordSize : (account+1)*KeyRecordSize]

			assert.Equal(t, want.Record(), states[account*testStateSize:(account+1)*testStateSize])
			assert.Equal(t, want.Root[:], key[32:])
			assert.Equal(t, bytes.Repeat([]byte{0xa5}, 32), key[:32])
		})
	}

	t.Run("log", func(t *testing.T) {
		entries := hook.AllEntries()
		require.Len(t, entries, 3)

		for account, entry := range entries {
			root := keys[account*KeyRecordSize+32 : (account+1)*KeyRecordSize]

			assert.Equal(t, logrus.InfoLevel, entry.Level)
			assert.Regexp(t, fmt.Sprintf(
				`^VRF tree of account %d: root 0x%x, [0-9.]+m?s per tree, `+
					`at most [0-9hm]+s left for %d accounts$`, account, root, 2-account),
				entry.Message)
			assert.NotContains(t, entry.Message, testVRFSeed)
		}
	})
}

func TestVRFStageResume(t *testing.T) {
	ctx := context.Background()
	calls := &atomic.Int64{}
	hasher := &cancellingHasher{Hasher: vrf.NewCPUHasher(), calls: calls, cancel: func() {}}
	stage := vrfStageRun{dir: t.TempDir(), min: 1, max: 4, hashers: []vrf.Hasher{hasher}}

	_, err := stage.run(ctx, t)
	require.NoError(t, err)
	require.EqualValues(t, 3, calls.Load())

	keys, states := stage.files(t)

	// Account 0 is below the range: its records are a hole in both files.
	require.Len(t, keys, 4*KeyRecordSize)
	require.Len(t, states, 4*testStateSize)
	assert.Equal(t, make([]byte, KeyRecordSize), keys[:KeyRecordSize])
	assert.Equal(t, make([]byte, testStateSize), states[:testStateSize])

	// Before the second run:
	//   account 1 has a state that no tree hashes to: it is kept as it is,
	//   account 2 has lost its state: it is hashed again,
	//   account 3 has lost its root in the key file: it is copied from the state,
	//   accounts 0 and 4 are new.
	marked := bytes.Clone(states)
	marked[testStateSize] ^= 0xff
	clear(marked[2*testStateSize : 3*testStateSize])
	require.NoError(t, os.WriteFile(stage.statePath(), marked, 0o644))

	lost := bytes.Clone(keys)
	clear(lost[3*KeyRecordSize+32:])
	clear(lost[2*KeyRecordSize+32 : 3*KeyRecordSize])
	require.NoError(t, os.WriteFile(stage.keyPath(), lost, 0o644))

	stage.min, stage.max = 0, 5

	hook, err := stage.run(ctx, t)
	require.NoError(t, err)

	keysAfter, statesAfter := stage.files(t)

	require.Len(t, keysAfter, 4*KeyRecordSize+KeyRecordSize)
	require.Len(t, statesAfter, 5*testStateSize)

	t.Run("a state with a root is kept", func(t *testing.T) {
		assert.Equal(t, marked[testStateSize:2*testStateSize], statesAfter[testStateSize:2*testStateSize])
		assert.Equal(t, marked[testStateSize], keysAfter[KeyRecordSize+32])
		assert.Equal(t, marked[testStateSize:testStateSize+32], keysAfter[KeyRecordSize+32:2*KeyRecordSize])
		assert.NotEqual(t, keys[KeyRecordSize+32:2*KeyRecordSize], keysAfter[KeyRecordSize+32:2*KeyRecordSize])
	})

	t.Run("a state without a root is hashed again", func(t *testing.T) {
		assert.Equal(t, states[2*testStateSize:3*testStateSize], statesAfter[2*testStateSize:3*testStateSize])
		assert.Equal(t, keys[2*KeyRecordSize:3*KeyRecordSize], keysAfter[2*KeyRecordSize:3*KeyRecordSize])
	})

	t.Run("the root of a kept state is copied to the key file", func(t *testing.T) {
		assert.Equal(t, states[3*testStateSize:4*testStateSize], statesAfter[3*testStateSize:4*testStateSize])
		assert.Equal(t, keys[3*KeyRecordSize:4*KeyRecordSize], keysAfter[3*KeyRecordSize:4*KeyRecordSize])
	})

	t.Run("new accounts are hashed", func(t *testing.T) {
		for _, account := range []uint64{0, 4} {
			want := accountState(t, account, testDepth)

			assert.Equal(t, want.Record(), statesAfter[account*testStateSize:(account+1)*testStateSize])
			assert.Equal(t, want.Root[:], keysAfter[account*KeyRecordSize+32:(account+1)*KeyRecordSize])
		}
	})

	t.Run("only the missing trees are hashed and logged", func(t *testing.T) {
		assert.EqualValues(t, 3+3, calls.Load())

		lines := messages(hook, "VRF tree of account ")
		require.Len(t, lines, 3)

		// The accounts left are those not looked at yet, hashed before or not.
		assert.Regexp(t, `^VRF tree of account 0: .* left for 4 accounts$`, lines[0])
		assert.Regexp(t, `^VRF tree of account 2: .* left for 2 accounts$`, lines[1])
		assert.Regexp(t, `^VRF tree of account 4: .* at most 0s left for 0 accounts$`, lines[2])
	})

	t.Run("a finished range hashes nothing", func(t *testing.T) {
		hook, err := stage.run(ctx, t)
		require.NoError(t, err)

		assert.Empty(t, hook.AllEntries())
		assert.EqualValues(t, 3+3, calls.Load())

		keysAgain, statesAgain := stage.files(t)

		assert.Equal(t, keysAfter, keysAgain)
		assert.Equal(t, statesAfter, statesAgain)
	})
}

func TestVRFStageHashers(t *testing.T) {
	const accounts = 12

	ctx := context.Background()

	reference := vrfStageRun{dir: t.TempDir(), min: 2, max: accounts, hashers: []vrf.Hasher{vrf.NewCPUHasher()}}

	_, err := reference.run(ctx, t)
	require.NoError(t, err)

	wantKeys, wantStates := reference.files(t)

	require.Len(t, wantKeys, accounts*KeyRecordSize)
	require.Len(t, wantStates, accounts*testStateSize)

	tests := []struct {
		name    string
		hashers []vrf.Hasher
	}{
		{name: "one device", hashers: []vrf.Hasher{referenceHasher(0)}},
		{name: "two devices", hashers: []vrf.Hasher{referenceHasher(0), referenceHasher(1)}},
		{
			name:    "more devices than accounts",
			hashers: []vrf.Hasher{referenceHasher(0), referenceHasher(1), referenceHasher(2), referenceHasher(3)},
		},
		{name: "a device and the cpu", hashers: []vrf.Hasher{referenceHasher(0), vrf.NewCPUHasher()}},
		{name: "two cpu hashers", hashers: []vrf.Hasher{vrf.NewCPUHasher(), vrf.NewCPUHasher()}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stage := vrfStageRun{dir: t.TempDir(), min: 2, max: accounts, hashers: tt.hashers}
			if tt.name == "more devices than accounts" {
				stage.min = accounts - 2
			}

			hook, err := stage.run(ctx, t)
			require.NoError(t, err)

			keys, states := stage.files(t)

			// A hasher is used by one goroutine, and every account by one hasher.
			lines := messages(hook, "VRF tree of account ")
			require.Len(t, lines, int(accounts-stage.min))
			assert.Regexp(t, ` left for 0 accounts$`, lines[len(lines)-1])

			from := stage.min
			assert.Equal(t, wantKeys[from*KeyRecordSize:], keys[from*KeyRecordSize:])
			assert.Equal(t, wantStates[from*testStateSize:], states[from*testStateSize:])
			assert.Equal(t, make([]byte, from*testStateSize), states[:from*testStateSize])

			// The stage closes no hasher: all of them still hash.
			for _, hasher := range tt.hashers {
				_, err := hasher.TreeState(ctx, mustHex32(t, testVRFSeed), testDepth)
				require.NoError(t, err)
				require.NoError(t, hasher.Close())
			}
		})
	}
}

func TestVRFStageDepth(t *testing.T) {
	ctx := context.Background()

	for _, depth := range []int{1, 4, 11} {
		t.Run(fmt.Sprintf("depth %d", depth), func(t *testing.T) {
			stage := vrfStageRun{
				dir: t.TempDir(), min: 0, max: 2, depth: depth, hashers: []vrf.Hasher{vrf.NewCPUHasher()},
			}

			_, err := stage.run(ctx, t)
			require.NoError(t, err)

			keys, states := stage.files(t)
			size := 36 + 32*depth

			require.Len(t, states, 2*size)

			for account := range uint64(2) {
				want := accountState(t, account, depth)

				assert.Equal(t, want.Record(), states[int(account)*size:int(account+1)*size])
				assert.Equal(t, want.Root[:], keys[account*KeyRecordSize+32:(account+1)*KeyRecordSize])
			}
		})
	}
}

func TestVRFStageHasherError(t *testing.T) {
	ctx := context.Background()

	closedHasher := func(index int) vrf.Hasher {
		hasher := referenceHasher(index)
		require.NoError(t, hasher.Close())

		return hasher
	}

	t.Run("names the account and the hasher", func(t *testing.T) {
		stage := vrfStageRun{dir: t.TempDir(), min: 3, max: 6, hashers: []vrf.Hasher{closedHasher(1)}}

		_, err := stage.run(ctx, t)
		require.EqualError(t, err, "failed to hash the VRF tree of account 3 on cuda:1 (reference): "+
			"the reference worker is closed")

		keys, states := stage.files(t)
		assert.Empty(t, keys)
		assert.Empty(t, states)
	})

	t.Run("a tree the device cannot hash", func(t *testing.T) {
		// The subtrees of the reference device are higher than the tree.
		stage := vrfStageRun{
			dir: t.TempDir(), min: 0, max: 1, depth: testSubtreeHeight - 1,
			hashers: []vrf.Hasher{referenceHasher(0)},
		}

		_, err := stage.run(ctx, t)
		require.EqualError(t, err, "failed to hash the VRF tree of account 0 on cuda:0 (reference): "+
			"invalid gpu subtree height 4: must be between 1 and 3")
	})

	t.Run("the first error stops all hashers", func(t *testing.T) {
		const accounts = 512

		stage := vrfStageRun{
			dir: t.TempDir(), min: 0, max: accounts,
			hashers: []vrf.Hasher{referenceHasher(0), closedHasher(7), referenceHasher(2)},
		}

		hook, err := stage.run(ctx, t)
		require.ErrorContains(t, err, "on cuda:7 (reference): the reference worker is closed")
		require.ErrorContains(t, err, "failed to hash the VRF tree of account ")

		// The closed hasher fails on the first account it is given, long before the
		// others are through the range.
		assert.Less(t, len(messages(hook, "VRF tree of account ")), accounts)
	})

	t.Run("a state file of another depth", func(t *testing.T) {
		// A hasher that returns a state of another size than the records of the file
		// does not get it written.
		dir := t.TempDir()

		keys, err := openRecordFile(filepath.Join(dir, "keys.bin"), KeyRecordSize)
		require.NoError(t, err)

		defer keys.Close()

		states, err := openRecordFile(filepath.Join(dir, "states.vrf"), vrf.StateRecordSize(testDepth+1))
		require.NoError(t, err)

		defer states.Close()

		log, _ := logrustest.NewNullLogger()
		stage := &vrfStage{
			log: log,
			cfg: Config{
				Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator,
				AccountMin: 0, AccountMax: 1, VRFDepth: testDepth,
			},
			hashers: []vrf.Hasher{vrf.NewCPUHasher()},
			keys:    keys,
			states:  states,
		}

		require.ErrorContains(t, stage.run(ctx), fmt.Sprintf("record of %d bytes", testStateSize))

		record, err := keys.Read(0)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, KeyRecordSize), record)
	})

	t.Run("an account that cannot be derived", func(t *testing.T) {
		stage := vrfStageRun{
			dir: t.TempDir(), min: 1 << 31, max: 1<<31 + 1, depth: 1,
			hashers: []vrf.Hasher{vrf.NewCPUHasher()},
		}

		_, err := stage.run(ctx, t)
		require.EqualError(t, err, "failed to derive the seed of account 2147483648: "+
			"index 2147483648 out of range [0, 2147483648)")

		keys, states := stage.files(t)
		assert.Empty(t, keys)
		assert.Empty(t, states)
	})
}

func TestVRFStageCancel(t *testing.T) {
	const accounts = 6

	reference := vrfStageRun{dir: t.TempDir(), min: 0, max: accounts, hashers: []vrf.Hasher{vrf.NewCPUHasher()}}

	_, err := reference.run(context.Background(), t)
	require.NoError(t, err)

	wantKeys, wantStates := reference.files(t)

	t.Run("cancelled before the run", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		stage := vrfStageRun{dir: t.TempDir(), min: 0, max: accounts, hashers: []vrf.Hasher{vrf.NewCPUHasher()}}

		hook, err := stage.run(ctx, t)
		require.Equal(t, context.Canceled, err)
		assert.Empty(t, hook.AllEntries())

		keys, states := stage.files(t)
		assert.Empty(t, keys)
		assert.Empty(t, states)
	})

	t.Run("deadline", func(t *testing.T) {
		ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel()

		stage := vrfStageRun{dir: t.TempDir(), min: 0, max: accounts, hashers: []vrf.Hasher{referenceHasher(0)}}

		_, err := stage.run(ctx, t)
		require.Equal(t, context.DeadlineExceeded, err)
	})

	tests := []struct {
		name    string
		hashers func() []vrf.Hasher
		after   int64
	}{
		{name: "cpu after one tree", hashers: func() []vrf.Hasher { return []vrf.Hasher{vrf.NewCPUHasher()} }, after: 1},
		{name: "device after three trees", hashers: func() []vrf.Hasher { return []vrf.Hasher{referenceHasher(0)} }, after: 3},
		{
			name:    "two devices after one tree",
			hashers: func() []vrf.Hasher { return []vrf.Hasher{referenceHasher(0), referenceHasher(1)} },
			after:   1,
		},
		{
			name:    "two devices after two trees",
			hashers: func() []vrf.Hasher { return []vrf.Hasher{referenceHasher(0), referenceHasher(1)} },
			after:   2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			calls := &atomic.Int64{}
			inner := tt.hashers()
			hashers := make([]vrf.Hasher, 0, len(inner))

			for _, hasher := range inner {
				hashers = append(hashers, &cancellingHasher{
					Hasher: hasher, calls: calls, after: tt.after, cancel: cancel,
				})
			}

			stage := vrfStageRun{dir: t.TempDir(), min: 0, max: accounts, hashers: hashers}

			_, err := stage.run(ctx, t)
			require.Equal(t, context.Canceled, err)

			// Every tree that was hashed is kept, in both files, and no tree was
			// started after the run was cancelled. A second device may have had a
			// tree in the making: that one is given up or finished.
			hashed := calls.Load()
			require.GreaterOrEqual(t, hashed, tt.after)
			require.LessOrEqual(t, hashed, tt.after+int64(len(hashers))-1)

			keys, states := stage.files(t)
			kept := int64(0)

			for account := range len(states) / testStateSize {
				state := states[account*testStateSize : (account+1)*testStateSize]
				if bytes.Equal(state, make([]byte, testStateSize)) {
					continue
				}

				kept++

				assert.Equal(t, wantStates[account*testStateSize:(account+1)*testStateSize], state)
				assert.Equal(t, wantKeys[account*KeyRecordSize:(account+1)*KeyRecordSize],
					keys[account*KeyRecordSize:(account+1)*KeyRecordSize])
			}

			assert.Equal(t, hashed, kept)

			// The second run hashes what is missing and nothing else.
			_, err = stage.run(context.Background(), t)
			require.NoError(t, err)

			keys, states = stage.files(t)

			assert.Equal(t, wantKeys, keys)
			assert.Equal(t, wantStates, states)
			assert.EqualValues(t, accounts, calls.Load())
		})
	}
}

// TestVRFStageGoroutines runs and cancels the stage many times: every goroutine of a
// run has ended when the run returns.
func TestVRFStageGoroutines(t *testing.T) {
	const (
		accounts = 8
		runs     = 25
	)

	closed := referenceHasher(2)
	require.NoError(t, closed.Close())

	dir := t.TempDir()
	before := runtime.NumGoroutine()

	for i := range runs {
		ctx, cancel := context.WithCancel(context.Background())
		calls := &atomic.Int64{}
		hashers := []vrf.Hasher{
			&cancellingHasher{Hasher: referenceHasher(0), calls: calls, after: int64(1 + i%3), cancel: cancel},
			&cancellingHasher{Hasher: referenceHasher(1), calls: calls, after: int64(1 + i%3), cancel: cancel},
			&cancellingHasher{Hasher: vrf.NewCPUHasher(), calls: calls, after: int64(1 + i%3), cancel: cancel},
		}

		if i%5 == 4 {
			hashers = append(hashers, closed)
		}

		stage := vrfStageRun{dir: filepath.Join(dir, fmt.Sprint(i)), min: 0, max: accounts, hashers: hashers}
		require.NoError(t, os.Mkdir(stage.dir, 0o755))

		_, err := stage.run(ctx, t)
		require.Error(t, err)

		cancel()
	}

	// Goroutines that have returned may take a moment to be gone.
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}

	if after := runtime.NumGoroutine(); after > before {
		stacks := make([]byte, 1<<20)
		stacks = stacks[:runtime.Stack(stacks, true)]

		t.Fatalf("%d goroutines before the runs, %d after:\n%s", before, after, stacks)
	}
}
