package keygen

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// keystoreDir is an output directory with the secrets directory Generator.Run makes.
func keystoreDir(t *testing.T) string {
	t.Helper()

	out := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(out, "secrets"), os.ModePerm))

	return out
}

// xmssStageRun is one run of the leanXMSS stage on the files of a directory.
type xmssStageRun struct {
	cfg Config
	// builders hash the keys; without one leanVM builds them.
	builders []xmss.Builder
	// journalNodes is the number of nodes from which on a key is continued after a
	// stop; 0 is the number of the generator.
	journalNodes int
}

func (r xmssStageRun) keyPath() string {
	return filepath.Join(r.cfg.OutDir, "keys.bin")
}

func (r xmssStageRun) cachePath() string {
	return filepath.Join(r.cfg.OutDir, "caches.xmss")
}

func (r xmssStageRun) run(ctx context.Context, t *testing.T) (*logrustest.Hook, error) {
	t.Helper()

	keys, err := openRecordFile(r.keyPath(), KeyRecordSize)
	require.NoError(t, err)

	log, hook := logrustest.NewNullLogger()
	stage := &xmssStage{
		log: log, cfg: r.cfg, keys: keys, builders: r.builders, journalNodes: r.journalNodes,
	}

	if stage.journalNodes == 0 {
		stage.journalNodes = journalNodes
	}

	if r.cfg.XMSSCache {
		stage.caches, err = openRecordFile(r.cachePath(), xmss.CacheSize(r.cfg.Leaves))
		require.NoError(t, err)
	}

	runErr := stage.run(ctx)

	require.NoError(t, keys.Close())

	if stage.caches != nil {
		require.NoError(t, stage.caches.Close())
	}

	return hook, runErr
}

func TestXMSSStageUnsupported(t *testing.T) {
	if xmss.Supported {
		t.Skip("this build has leanXMSS support")
	}

	for _, cache := range []bool{false, true} {
		stage := xmssStageRun{cfg: Config{
			Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 3,
			OutDir: keystoreDir(t), Leaves: testLeaves, XMSSCache: cache,
			MaxParallel: 1,
		}}

		hook, err := stage.run(context.Background(), t)
		require.ErrorIs(t, err, xmss.ErrUnsupported)
		require.ErrorContains(t, err, "failed to build the leanXMSS key of account 0: ")

		assert.Empty(t, hook.AllEntries())
		assert.Empty(t, readFile(t, stage.keyPath()))
		assert.NoDirExists(t, filepath.Join(stage.cfg.OutDir, "keys"))
	}
}

func TestXMSSStage(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()
	seed := testSeed()
	stage := xmssStageRun{cfg: Config{
		Seed: seed, ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 2,
		OutDir: keystoreDir(t), Leaves: testLeaves, XMSSCache: true,
		MaxParallel: 2,
	}}

	// The stage writes the first half of a key record and leaves the second half,
	// the VRF root, to the other stage. A record without a public key is built.
	roots := make([]byte, 2*KeyRecordSize)
	for account := range 2 {
		for i := pubkeySize; i < KeyRecordSize; i++ {
			roots[account*KeyRecordSize+i] = 0x5a
		}
	}

	require.NoError(t, os.WriteFile(stage.keyPath(), roots, 0o644))

	hook, err := stage.run(ctx, t)
	require.NoError(t, err)

	keys := readFile(t, stage.keyPath())
	caches := readFile(t, stage.cachePath())

	require.Len(t, keys, 2*KeyRecordSize)
	require.Len(t, caches, 2*testCacheSize)

	t.Run("public keys", func(t *testing.T) {
		assert.Equal(t, testPubkey, hex.EncodeToString(keys[:40]))
		assert.NotEqual(t, keys[:40], keys[80:120])
		assert.NotEqual(t, make([]byte, 40), keys[80:120])
		assert.Equal(t, roots[40:80], keys[40:80])
		assert.Equal(t, roots[40:80], keys[120:160])
	})

	t.Run("tree caches", func(t *testing.T) {
		for account := range uint64(2) {
			seeds, err := erc8517.Derive(seed, 1, erc8517.RoleValidator, account, 0)
			require.NoError(t, err)

			pubkey := [pubkeySize]byte(keys[account*KeyRecordSize:])
			cache := caches[account*testCacheSize : (account+1)*testCacheSize]

			require.NoError(t, xmss.VerifyCache(seeds.XMSS, pubkey, cache), "account %d", account)
		}

		assert.Equal(t, testXMSSSeed, func() string {
			seeds, err := erc8517.Derive(seed, 1, erc8517.RoleValidator, 0, 0)
			require.NoError(t, err)

			return hex.EncodeToString(seeds.XMSS[:])
		}())
	})

	t.Run("log", func(t *testing.T) {
		assert.Equal(t, []string{"leanXMSS public key 2/2"}, messages(hook, ""))
	})

	t.Run("cancelled before the run", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(ctx)
		cancel()

		idle := xmssStageRun{cfg: stage.cfg}
		idle.cfg.OutDir = keystoreDir(t)

		hook, err := idle.run(cancelled, t)
		require.Equal(t, context.Canceled, err)

		assert.Empty(t, hook.AllEntries())
		assert.Empty(t, readFile(t, idle.keyPath()))
		assert.Empty(t, readFile(t, idle.cachePath()))
		assert.NoDirExists(t, filepath.Join(idle.cfg.OutDir, "keys"))
	})

	t.Run("public key only", func(t *testing.T) {
		// Without tree caches the key is derived another way; account 1 alone leaves
		// a hole for account 0.
		plain := xmssStageRun{cfg: Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 1, AccountMax: 2,
			OutDir: keystoreDir(t), Leaves: testLeaves, MaxParallel: 4,
		}}

		hook, err := plain.run(ctx, t)
		require.NoError(t, err)

		plainKeys := readFile(t, plain.keyPath())

		require.Len(t, plainKeys, KeyRecordSize+40)
		assert.Equal(t, make([]byte, KeyRecordSize), plainKeys[:KeyRecordSize])
		assert.Equal(t, keys[80:120], plainKeys[80:])

		assert.NoFileExists(t, plain.cachePath())
		assert.NoDirExists(t, filepath.Join(plain.cfg.OutDir, "keys"))

		secrets, err := os.ReadDir(filepath.Join(plain.cfg.OutDir, "secrets"))
		require.NoError(t, err)
		assert.Empty(t, secrets)

		assert.Equal(t, []string{"leanXMSS public key 1/1"}, messages(hook, ""))
	})

	t.Run("keys over other leaves are other keys", func(t *testing.T) {
		other := xmssStageRun{cfg: stage.cfg}
		other.cfg.OutDir = keystoreDir(t)
		other.cfg.Leaves = pq.Range{First: 0, Last: 2047}

		_, err := other.run(ctx, t)
		require.NoError(t, err)

		otherKeys := readFile(t, other.keyPath())
		otherCaches := readFile(t, other.cachePath())

		// Two nodes of level 10 per key.
		require.Len(t, otherCaches, 2*(8+2*20))
		require.Len(t, otherKeys, KeyRecordSize+40)
		assert.NotEqual(t, keys[:40], otherKeys[:40])
		assert.NotEqual(t, keys[80:120], otherKeys[80:120])

		seeds, err := erc8517.Derive(seed, 1, erc8517.RoleValidator, 1, 0)
		require.NoError(t, err)
		require.NoError(t, xmss.VerifyCache(
			seeds.XMSS, [pubkeySize]byte(otherKeys[80:120]), otherCaches[8+2*20:]))
	})
}

// TestXMSSStageResume runs the stage on files of an earlier run: a key that is stored
// is not built again.
func TestXMSSStageResume(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()
	config := func(cache bool) Config {
		return Config{
			Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 3,
			OutDir: keystoreDir(t), Leaves: testLeaves, XMSSCache: cache,
			MaxParallel: 2,
		}
	}

	t.Run("with tree caches", func(t *testing.T) {
		stage := xmssStageRun{cfg: config(true)}

		_, err := stage.run(ctx, t)
		require.NoError(t, err)

		keys := readFile(t, stage.keyPath())
		caches := readFile(t, stage.cachePath())

		// Before the second run:
		//   account 0 has a public key and a cache no key has: both are kept,
		//   account 1 has lost its cache: the key is built again,
		//   account 2 has lost its public key: the key is built again.
		marked := append([]byte(nil), keys...)
		marked[0] ^= 0xff
		clear(marked[2*KeyRecordSize:])
		require.NoError(t, os.WriteFile(stage.keyPath(), marked, 0o644))

		markedCaches := append([]byte(nil), caches...)
		markedCaches[8] ^= 0xff
		clear(markedCaches[testCacheSize : 2*testCacheSize])
		markedCaches[2*testCacheSize+8] ^= 0xff
		require.NoError(t, os.WriteFile(stage.cachePath(), markedCaches, 0o644))

		hook, err := stage.run(ctx, t)
		require.NoError(t, err)
		assert.Equal(t, []string{"leanXMSS public key 3/3"}, messages(hook, ""))

		keysAfter := readFile(t, stage.keyPath())
		cachesAfter := readFile(t, stage.cachePath())

		assert.Equal(t, marked[:40], keysAfter[:40])
		assert.Equal(t, markedCaches[:testCacheSize], cachesAfter[:testCacheSize])
		assert.Equal(t, keys[40:], keysAfter[40:])
		assert.Equal(t, caches[testCacheSize:], cachesAfter[testCacheSize:])

	})

	t.Run("without tree caches", func(t *testing.T) {
		stage := xmssStageRun{cfg: config(false)}

		_, err := stage.run(ctx, t)
		require.NoError(t, err)

		keys := readFile(t, stage.keyPath())

		marked := append([]byte(nil), keys...)
		marked[0] ^= 0xff
		clear(marked[KeyRecordSize : KeyRecordSize+40])
		require.NoError(t, os.WriteFile(stage.keyPath(), marked, 0o644))

		_, err = stage.run(ctx, t)
		require.NoError(t, err)

		keysAfter := readFile(t, stage.keyPath())

		assert.Equal(t, marked[:40], keysAfter[:40])
		assert.Equal(t, keys[40:], keysAfter[40:])
	})

	t.Run("tree caches asked for after a run without", func(t *testing.T) {
		stage := xmssStageRun{cfg: config(false)}

		_, err := stage.run(ctx, t)
		require.NoError(t, err)

		keys := readFile(t, stage.keyPath())

		stage.cfg.XMSSCache = true

		_, err = stage.run(ctx, t)
		require.NoError(t, err)

		assert.Equal(t, keys, readFile(t, stage.keyPath()))

		caches := readFile(t, stage.cachePath())
		require.Len(t, caches, 3*testCacheSize)

		for account := range uint64(3) {
			seeds, err := erc8517.Derive(testSeed(), 1, erc8517.RoleValidator, account, 0)
			require.NoError(t, err)
			require.NoError(t, xmss.VerifyCache(seeds.XMSS,
				[pubkeySize]byte(keys[account*KeyRecordSize:]),
				caches[account*testCacheSize:(account+1)*testCacheSize]))
		}
	})
}

// TestXMSSStageCancel cancels the stage while keys are built: leanVM cannot stop a
// build, so the stage gives the keys in the making up and returns at once.
func TestXMSSStageCancel(t *testing.T) {
	requireXMSS(t)

	// 2^17 leaves take seconds per key.
	stage := xmssStageRun{cfg: Config{
		Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 4,
		OutDir: keystoreDir(t), Leaves: pq.Range{First: 0, Last: 1<<17 - 1},
		XMSSCache: true, MaxParallel: 2,
	}}

	ctx, cancel := context.WithCancel(context.Background())
	timer := time.AfterFunc(100*time.Millisecond, cancel)

	defer timer.Stop()
	defer cancel()

	start := time.Now()
	hook, err := stage.run(ctx, t)

	require.Equal(t, context.Canceled, err)
	assert.Less(t, time.Since(start), time.Second)
	assert.Empty(t, hook.AllEntries())

	// No key was finished: nothing is written.
	assert.Empty(t, readFile(t, stage.keyPath()))
	assert.Empty(t, readFile(t, stage.cachePath()))
	assert.NoDirExists(t, filepath.Join(stage.cfg.OutDir, "keys"))
}

// recordingBuilder hashes with the CPU builder, as the generator sees a GPU, and records
// the nodes it is asked for. With stopAfter it cancels a context when it has handed
// over that many runs of nodes.
type recordingBuilder struct {
	name string

	mu        sync.Mutex
	asked     [][2]int // first node and count
	handed    int
	stopAfter int
	stop      context.CancelFunc
	err       error
}

var _ xmss.Builder = (*recordingBuilder)(nil)

func (b *recordingBuilder) Name() string {
	return b.name
}

func (b *recordingBuilder) Nodes(
	ctx context.Context, t *xmss.Tree, first uint32, count int, emit func(uint32, []xmss.Node) error,
) error {
	b.mu.Lock()
	b.asked = append(b.asked, [2]int{int(first), count})
	b.mu.Unlock()

	if b.err != nil {
		return b.err
	}

	// A run per node, so that a key can be stopped between two of its nodes.
	for i := range count {
		at := first + uint32(i)

		err := xmss.NewCPUBuilder().Nodes(ctx, t, at, 1, func(at uint32, nodes []xmss.Node) error {
			if err := emit(at, nodes); err != nil {
				return err
			}

			b.mu.Lock()
			defer b.mu.Unlock()

			if b.handed++; b.handed == b.stopAfter {
				b.stop()
			}

			return nil
		})
		if err != nil {
			return err
		}
	}

	return nil
}

// TestXMSSStageBuilders builds keys on builders, as on GPUs, and compares the files with
// those of leanVM.
func TestXMSSStageBuilders(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()

	// Exercise a partial cache node, a whole one, and multiple whole nodes.
	for _, leaves := range []pq.Range{testLeaves, {First: 0, Last: 1023}, {Last: 4095}} {
		t.Run(leaves.String(), func(t *testing.T) {
			config := func() Config {
				return Config{
					Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 1,
					AccountMax: 3, OutDir: keystoreDir(t), Leaves: leaves,
					XMSSCache: true, MaxParallel: 2,
				}
			}

			leanVM := xmssStageRun{cfg: config()}

			_, err := leanVM.run(ctx, t)
			require.NoError(t, err)

			built := xmssStageRun{
				cfg:      config(),
				builders: []xmss.Builder{&recordingBuilder{name: "a"}, &recordingBuilder{name: "b"}},
			}

			hook, err := built.run(ctx, t)
			require.NoError(t, err)

			assert.Equal(t, readFile(t, leanVM.keyPath()), readFile(t, built.keyPath()))
			assert.Equal(t, readFile(t, leanVM.cachePath()), readFile(t, built.cachePath()))
			assert.Equal(t, []string{"leanXMSS public key 2/2"}, messages(hook, "leanXMSS public key"))

			keys := readFile(t, built.keyPath())
			// Without a tree cache the keys are the same.
			plain := xmssStageRun{cfg: config(), builders: []xmss.Builder{&recordingBuilder{name: "a"}}}
			plain.cfg.XMSSCache = false

			_, err = plain.run(ctx, t)
			require.NoError(t, err)
			assert.Equal(t, keys, readFile(t, plain.keyPath()))
			assert.NoFileExists(t, plain.cachePath())
		})
	}
}

// TestXMSSStageBuildersResume stops a key between two of its nodes and continues it:
// the nodes the journal of the key names, and no others, are not hashed again.
func TestXMSSStageBuildersResume(t *testing.T) {
	// Four cache nodes allow a stop and resume halfway through the tree.
	leaves := pq.Range{Last: 4095}

	seeds, err := erc8517.Derive(testSeed(), 1, erc8517.RoleValidator, 0, 0)
	require.NoError(t, err)

	want, err := xmss.ComputeKey(context.Background(), seeds.XMSS, leaves)
	require.NoError(t, err)

	// stoppedRun is a run of account 0, with keys that are continued from journalFrom
	// nodes on, that was stopped when two of the four nodes were hashed.
	stoppedRun := func(t *testing.T, journalFrom int) xmssStageRun {
		t.Helper()

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		stage := xmssStageRun{
			cfg: Config{
				Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0,
				AccountMax: 1, OutDir: keystoreDir(t), Leaves: leaves, XMSSCache: true,
				MaxParallel: 1,
			},
			builders:     []xmss.Builder{&recordingBuilder{name: "gpu", stopAfter: 2, stop: cancel}},
			journalNodes: journalFrom,
		}

		hook, err := stage.run(ctx, t)
		require.Equal(t, context.Canceled, err)
		assert.Empty(t, messages(hook, "leanXMSS public key"))

		// The two nodes that were hashed are stored, the public key is not.
		assert.Empty(t, readFile(t, stage.keyPath()))

		caches := readFile(t, stage.cachePath())
		require.Len(t, caches, 8+2*20)
		assert.Equal(t, want.Cache[8:8+2*20], caches[8:])

		return stage
	}

	// resume runs the stage again and returns the nodes it asked a builder for.
	resume := func(t *testing.T, stage xmssStageRun) ([][2]int, *logrustest.Hook) {
		t.Helper()

		builder := &recordingBuilder{name: "gpu"}
		stage.builders = []xmss.Builder{builder}

		hook, err := stage.run(context.Background(), t)
		require.NoError(t, err)

		// The key is done and its journal gone.
		assert.Equal(t, want.PublicKey[:], readFile(t, stage.keyPath()))
		assert.Equal(t, want.Cache, readFile(t, stage.cachePath()))
		assert.NoFileExists(t, stage.cachePath()+".0.part")

		return builder.asked, hook
	}

	t.Run("the nodes of the journal are not hashed again", func(t *testing.T) {
		stage := stoppedRun(t, 1)

		// A record per run of nodes: two runs of one node.
		require.Len(t, readFile(t, stage.cachePath()+".0.part"), 2*journalRecordSize)

		asked, hook := resume(t, stage)

		assert.Equal(t, [][2]int{{2, 2}}, asked)
		assert.Equal(t, []string{
			"leanXMSS key of account 0: continued at 50%, 2 of 4 nodes are stored",
			"leanXMSS key of account 0: 75%",
			"leanXMSS public key 1/1",
		}, messages(hook, "leanXMSS"))

		// A third run finds the key and asks for nothing.
		asked, _ = resume(t, stage)
		assert.Empty(t, asked)
	})

	t.Run("a node that is not what the journal names is hashed again", func(t *testing.T) {
		stage := stoppedRun(t, 1)

		// A write of node 1 that a crash tore: half of the node is there.
		caches := readFile(t, stage.cachePath())
		clear(caches[8+20+10:])
		require.NoError(t, os.WriteFile(stage.cachePath(), caches, 0o644))

		asked, _ := resume(t, stage)
		assert.Equal(t, [][2]int{{1, 3}}, asked)
	})

	t.Run("nodes without a journal are hashed again", func(t *testing.T) {
		stage := stoppedRun(t, 1)
		require.NoError(t, os.Remove(stage.cachePath()+".0.part"))

		asked, _ := resume(t, stage)
		assert.Equal(t, [][2]int{{0, 4}}, asked)
	})

	t.Run("a journal a crash cut short", func(t *testing.T) {
		stage := stoppedRun(t, 1)
		path := stage.cachePath() + ".0.part"

		// Half a record at its end.
		journal := readFile(t, path)
		journal = append(journal, journal[:journalRecordSize/2]...)
		require.NoError(t, os.WriteFile(path, journal, 0o644))

		asked, _ := resume(t, stage)
		assert.Equal(t, [][2]int{{2, 2}}, asked)
	})

	t.Run("records that name no nodes of the key", func(t *testing.T) {
		stage := stoppedRun(t, 1)
		path := stage.cachePath() + ".0.part"

		// The record of node 0 with the first node 7, with no nodes, and with more
		// nodes than the key has.
		journal := readFile(t, path)
		record := journal[:journalRecordSize]

		for _, change := range [][2]uint32{{7, 1}, {0, 0}, {3, 2}, {0, 5}} {
			bad := append([]byte(nil), record...)
			binary.LittleEndian.PutUint32(bad, change[0])
			binary.LittleEndian.PutUint32(bad[4:], change[1])
			journal = append(journal, bad...)
		}

		require.NoError(t, os.WriteFile(path, journal, 0o644))

		asked, _ := resume(t, stage)
		assert.Equal(t, [][2]int{{2, 2}}, asked)
	})

	t.Run("a key of one job is hashed again", func(t *testing.T) {
		// The number of the generator: a key is continued when it has more nodes than
		// a job of a GPU.
		stage := stoppedRun(t, 0)
		assert.NoFileExists(t, stage.cachePath()+".0.part")

		asked, hook := resume(t, stage)
		assert.Equal(t, [][2]int{{0, 4}}, asked)
		assert.Empty(t, messages(hook, "leanXMSS key of account 0: continued"))
	})

	t.Run("a journal that is left when the key is done is removed", func(t *testing.T) {
		stage := stoppedRun(t, 1)

		_, _ = resume(t, stage)

		// The run ended after the public key was stored and before the journal went.
		require.NoError(t, os.WriteFile(stage.cachePath()+".0.part", []byte("left"), 0o644))

		asked, _ := resume(t, stage)
		assert.Empty(t, asked)
	})
}

func TestXMSSStageBuildersErrors(t *testing.T) {
	cfg := Config{
		Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 3, AccountMax: 6,
		OutDir: keystoreDir(t), Leaves: pq.Range{First: 0, Last: 1023}, XMSSCache: true,
		MaxParallel: 1,
	}

	t.Run("names the account and the builder", func(t *testing.T) {
		failing := &recordingBuilder{name: "cuda:1 (reference)", err: errors.New("the gpu fell off the bus")}
		stage := xmssStageRun{cfg: cfg, builders: []xmss.Builder{failing}}

		hook, err := stage.run(context.Background(), t)
		require.ErrorContains(t, err, " on cuda:1 (reference): the gpu fell off the bus")
		require.ErrorContains(t, err, "failed to build the leanXMSS key of account ")
		assert.Empty(t, hook.AllEntries())
		assert.Empty(t, readFile(t, stage.keyPath()))
	})

	t.Run("cancelled before the run", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		idle := &recordingBuilder{name: "gpu"}
		stage := xmssStageRun{cfg: cfg, builders: []xmss.Builder{idle}}
		stage.cfg.OutDir = keystoreDir(t)

		_, err := stage.run(ctx, t)
		require.Equal(t, context.Canceled, err)
		assert.Empty(t, idle.asked)
	})

	t.Run("an account that cannot be derived", func(t *testing.T) {
		stage := xmssStageRun{cfg: cfg, builders: []xmss.Builder{&recordingBuilder{name: "gpu"}}}
		stage.cfg.OutDir = keystoreDir(t)
		stage.cfg.AccountMin, stage.cfg.AccountMax = 1<<31, 1<<31+1

		_, err := stage.run(context.Background(), t)
		require.EqualError(t, err, "failed to build the leanXMSS key of account 2147483648 on gpu: "+
			"index 2147483648 out of range [0, 2147483648)")
	})
}
