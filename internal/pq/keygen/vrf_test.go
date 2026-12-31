package keygen

import (
	"bytes"
	"context"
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

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

// vrfStageRun is one run of the VRF stage on the files of a directory.
type vrfStageRun struct {
	dir     string
	min     uint64
	max     uint64
	slots   *pq.Range // nil: testSlots
	hashers []vrf.Hasher
}

// range returns the slots of the run.
func (r vrfStageRun) slotRange() pq.Range {
	if r.slots == nil {
		return testSlots
	}

	return *r.slots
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

	slots := r.slotRange()

	keys, err := openRecordFile(r.keyPath(), KeyRecordSize)
	require.NoError(t, err)

	states, err := openRecordFile(r.statePath(), rootSize+vrf.CacheSize(slots))
	require.NoError(t, err)

	log, hook := logrustest.NewNullLogger()

	stage := &vrfStage{
		log: log,
		cfg: Config{
			Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator,
			AccountMin: r.min, AccountMax: r.max, VRF: true, VRFSlots: slots,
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

// accountKey hashes the VRF key of a validator account of the test seed on the CPU.
func accountKey(t *testing.T, account uint64, slots pq.Range) vrf.Key {
	t.Helper()

	seeds, err := erc8517.Derive(testSeed(), 1, erc8517.RoleValidator, account, 0)
	require.NoError(t, err)
	require.NotNil(t, seeds.VRF)

	key, err := vrf.ComputeKey(context.Background(), *seeds.VRF, slots)
	require.NoError(t, err)

	return key
}

// stateRecord is the record of a key in the state file: the root, then the cache.
func stateRecord(key vrf.Key) []byte {
	return append(bytes.Clone(key.Root[:]), key.Cache...)
}

// fixedHasher returns the same key for every seed.
type fixedHasher struct {
	key vrf.Key
}

var _ vrf.Hasher = (*fixedHasher)(nil)

func (*fixedHasher) Name() string  { return "fixed" }
func (*fixedHasher) UsesCPU() bool { return false }
func (*fixedHasher) Close() error  { return nil }

func (h *fixedHasher) Key(context.Context, [32]byte, pq.Range) (vrf.Key, error) {
	return h.key, nil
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

	t.Run("account 0 has the key of its VRF seed", func(t *testing.T) {
		want, err := vrf.ComputeKey(ctx, mustHex32(t, testVRFSeed), testSlots)
		require.NoError(t, err)

		assert.Equal(t, want.Root[:], keys[40:80])
		assert.Equal(t, want.Root[:], states[:40])
		assert.Equal(t, want.Cache, states[40:testStateSize])
	})

	for account := range uint64(3) {
		t.Run(fmt.Sprintf("account %d", account), func(t *testing.T) {
			want := accountKey(t, account, testSlots)
			key := keys[account*KeyRecordSize : (account+1)*KeyRecordSize]

			assert.Equal(t, stateRecord(want), states[account*testStateSize:(account+1)*testStateSize])
			assert.Equal(t, want.Root[:], key[40:])
			assert.Equal(t, bytes.Repeat([]byte{0xa5}, 40), key[:40])
		})
	}

	t.Run("log", func(t *testing.T) {
		entries := hook.AllEntries()
		require.Len(t, entries, 3)

		for account, entry := range entries {
			root := keys[account*KeyRecordSize+40 : (account+1)*KeyRecordSize]

			assert.Equal(t, logrus.InfoLevel, entry.Level)
			assert.Regexp(t, fmt.Sprintf(
				`^VRF key of account %d: root 0x%x, [0-9.]+m?s per key, `+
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
	clear(lost[3*KeyRecordSize+40:])
	clear(lost[2*KeyRecordSize+40 : 3*KeyRecordSize])
	require.NoError(t, os.WriteFile(stage.keyPath(), lost, 0o644))

	stage.min, stage.max = 0, 5

	hook, err := stage.run(ctx, t)
	require.NoError(t, err)

	keysAfter, statesAfter := stage.files(t)

	require.Len(t, keysAfter, 4*KeyRecordSize+KeyRecordSize)
	require.Len(t, statesAfter, 5*testStateSize)

	t.Run("a state with a root is kept", func(t *testing.T) {
		assert.Equal(t, marked[testStateSize:2*testStateSize], statesAfter[testStateSize:2*testStateSize])
		assert.Equal(t, marked[testStateSize], keysAfter[KeyRecordSize+40])
		assert.Equal(t, marked[testStateSize:testStateSize+40], keysAfter[KeyRecordSize+40:2*KeyRecordSize])
		assert.NotEqual(t, keys[KeyRecordSize+40:2*KeyRecordSize], keysAfter[KeyRecordSize+40:2*KeyRecordSize])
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
			want := accountKey(t, account, testSlots)

			assert.Equal(t, stateRecord(want), statesAfter[account*testStateSize:(account+1)*testStateSize])
			assert.Equal(t, want.Root[:], keysAfter[account*KeyRecordSize+40:(account+1)*KeyRecordSize])
		}
	})

	t.Run("only the missing trees are hashed and logged", func(t *testing.T) {
		assert.EqualValues(t, 3+3, calls.Load())

		lines := messages(hook, "VRF key of account ")
		require.Len(t, lines, 3)

		// The accounts left are those not looked at yet, hashed before or not.
		assert.Regexp(t, `^VRF key of account 0: .* left for 4 accounts$`, lines[0])
		assert.Regexp(t, `^VRF key of account 2: .* left for 2 accounts$`, lines[1])
		assert.Regexp(t, `^VRF key of account 4: .* at most 0s left for 0 accounts$`, lines[2])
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
			lines := messages(hook, "VRF key of account ")
			require.Len(t, lines, int(accounts-stage.min))
			assert.Regexp(t, ` left for 0 accounts$`, lines[len(lines)-1])

			from := stage.min
			assert.Equal(t, wantKeys[from*KeyRecordSize:], keys[from*KeyRecordSize:])
			assert.Equal(t, wantStates[from*testStateSize:], states[from*testStateSize:])
			assert.Equal(t, make([]byte, from*testStateSize), states[:from*testStateSize])

			// The stage closes no hasher: all of them still hash.
			for _, hasher := range tt.hashers {
				_, err := hasher.Key(ctx, mustHex32(t, testVRFSeed), testSlots)
				require.NoError(t, err)
				require.NoError(t, hasher.Close())
			}
		})
	}
}

// TestVRFStageSlots hashes keys over ranges of other sizes: the size of a state record
// follows from the range.
func TestVRFStageSlots(t *testing.T) {
	ctx := context.Background()

	for _, slots := range []pq.Range{{First: 9, Last: 9}, {First: 100, Last: 4000}, {Last: 1<<16 - 1}} {
		t.Run(slots.String(), func(t *testing.T) {
			stage := vrfStageRun{
				dir: t.TempDir(), min: 0, max: 2, slots: &slots, hashers: []vrf.Hasher{vrf.NewCPUHasher()},
			}

			_, err := stage.run(ctx, t)
			require.NoError(t, err)

			keys, states := stage.files(t)
			size := 40 + vrf.CacheSize(slots)

			require.Len(t, states, 2*size)

			for account := range uint64(2) {
				want := accountKey(t, account, slots)

				assert.Equal(t, stateRecord(want), states[int(account)*size:int(account+1)*size])
				assert.Equal(t, want.Root[:], keys[account*KeyRecordSize+40:(account+1)*KeyRecordSize])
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
		require.EqualError(t, err, "failed to hash the VRF key of account 3 on cuda:1 (reference): "+
			"the device is closed")

		keys, states := stage.files(t)
		assert.Empty(t, keys)
		assert.Empty(t, states)
	})

	t.Run("a key the hasher gets wrong", func(t *testing.T) {
		good := accountKey(t, 0, testSlots)

		tests := []struct {
			name string
			key  vrf.Key
			want string
		}{
			{"zero root", vrf.Key{Cache: good.Cache},
				"the VRF key of account 0 has a zero root on fixed"},
			{"short cache", vrf.Key{Root: good.Root, Cache: good.Cache[:len(good.Cache)-40]},
				"the VRF cache of account 0 has 608 bytes on fixed, want 648"},
			{"long cache", vrf.Key{Root: good.Root, Cache: append(bytes.Clone(good.Cache), 0)},
				"the VRF cache of account 0 has 649 bytes on fixed, want 648"},
			{"no cache", vrf.Key{Root: good.Root},
				"the VRF cache of account 0 has 0 bytes on fixed, want 648"},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				stage := vrfStageRun{
					dir: t.TempDir(), min: 0, max: 1, hashers: []vrf.Hasher{&fixedHasher{key: tt.key}},
				}

				_, err := stage.run(ctx, t)
				require.EqualError(t, err, tt.want)

				keys, states := stage.files(t)
				assert.Empty(t, keys)
				assert.Empty(t, states)
			})
		}
	})

	t.Run("the first error stops all hashers", func(t *testing.T) {
		const accounts = 512

		stage := vrfStageRun{
			dir: t.TempDir(), min: 0, max: accounts,
			hashers: []vrf.Hasher{referenceHasher(0), closedHasher(7), referenceHasher(2)},
		}

		hook, err := stage.run(ctx, t)
		require.ErrorContains(t, err, "on cuda:7 (reference): the device is closed")
		require.ErrorContains(t, err, "failed to hash the VRF key of account ")

		// The closed hasher fails on the first account it is given, long before the
		// others are through the range.
		assert.Less(t, len(messages(hook, "VRF key of account ")), accounts)
	})

	t.Run("a state file of another range", func(t *testing.T) {
		// A key whose cache is larger than the records of the file is not written.
		dir := t.TempDir()

		keys, err := openRecordFile(filepath.Join(dir, "keys.bin"), KeyRecordSize)
		require.NoError(t, err)

		defer keys.Close()

		states, err := openRecordFile(filepath.Join(dir, "states.vrf"), testStateSize-40)
		require.NoError(t, err)

		defer states.Close()

		log, _ := logrustest.NewNullLogger()
		stage := &vrfStage{
			log: log,
			cfg: Config{
				Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator,
				AccountMin: 0, AccountMax: 1, VRF: true, VRFSlots: testSlots,
			},
			hashers: []vrf.Hasher{vrf.NewCPUHasher()},
			keys:    keys,
			states:  states,
		}

		require.ErrorContains(t, stage.run(ctx),
			fmt.Sprintf("648 bytes at offset 40 do not fit a record of %d bytes", testStateSize-40))

		record, err := keys.Read(0)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, KeyRecordSize), record)

		state, err := states.Read(0)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, testStateSize-40), state)
	})

	t.Run("an account that cannot be derived", func(t *testing.T) {
		stage := vrfStageRun{
			dir: t.TempDir(), min: 1 << 31, max: 1<<31 + 1,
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
		{name: "cpu after one key", hashers: func() []vrf.Hasher { return []vrf.Hasher{vrf.NewCPUHasher()} }, after: 1},
		{name: "cancel during the last key", hashers: func() []vrf.Hasher { return []vrf.Hasher{vrf.NewCPUHasher()} }, after: accounts},
		{name: "device after three keys", hashers: func() []vrf.Hasher { return []vrf.Hasher{referenceHasher(0)} }, after: 3},
		{
			name:    "two devices after one key",
			hashers: func() []vrf.Hasher { return []vrf.Hasher{referenceHasher(0), referenceHasher(1)} },
			after:   1,
		},
		{
			name:    "two devices after two keys",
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
