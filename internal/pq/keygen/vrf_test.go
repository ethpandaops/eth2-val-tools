package keygen

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// vrfStageRun is one run of the VRF stage on the files of a directory.
type vrfStageRun struct {
	cfg Config
}

func (r vrfStageRun) keyPath() string {
	return filepath.Join(r.cfg.OutDir, "keys.bin")
}

func (r vrfStageRun) statePath() string {
	return filepath.Join(r.cfg.OutDir, "states.vrf")
}

func (r vrfStageRun) run(ctx context.Context, t *testing.T) (*logrustest.Hook, error) {
	t.Helper()

	keys, err := openRecordFile(r.keyPath(), KeyRecordSize)
	require.NoError(t, err)

	states, err := openRecordFile(r.statePath(), testStateSize)
	require.NoError(t, err)

	log, hook := logrustest.NewNullLogger()
	stage := &vrfStage{log: log, cfg: r.cfg, keys: keys, states: states}

	runErr := stage.run(ctx)

	require.NoError(t, keys.Close())
	require.NoError(t, states.Close())

	return hook, runErr
}

func vrfStageConfig(outDir string) Config {
	return Config{
		Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 3,
		OutDir: outDir, VRF: true, VRFSlots: testSlots, MaxParallel: 2,
	}
}

func TestVRFStageUnsupported(t *testing.T) {
	if xmss.Supported {
		t.Skip("this build has leanXMSS support")
	}

	stage := vrfStageRun{cfg: vrfStageConfig(t.TempDir())}

	hook, err := stage.run(context.Background(), t)
	require.ErrorIs(t, err, xmss.ErrUnsupported)
	require.ErrorContains(t, err, "failed to build the VRF key of account ")
	assert.Empty(t, hook.AllEntries())
}

func TestVRFStage(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()
	stage := vrfStageRun{cfg: vrfStageConfig(t.TempDir())}

	// The stage writes the second half of a key record and leaves the first half,
	// the public key, to the other stage.
	pubkeys := make([]byte, 3*KeyRecordSize)
	for i := range pubkeys {
		pubkeys[i] = 0x5a
	}

	require.NoError(t, os.WriteFile(stage.keyPath(), pubkeys, 0o644))

	hook, err := stage.run(ctx, t)
	require.NoError(t, err)

	keys := readFile(t, stage.keyPath())
	states := readFile(t, stage.statePath())

	require.Len(t, keys, 3*KeyRecordSize)
	require.Len(t, states, 3*testStateSize)

	for account := range uint64(3) {
		seeds, err := erc8517.Derive(stage.cfg.Seed, 1, erc8517.RoleValidator, account)
		require.NoError(t, err)
		require.NotNil(t, seeds.VRF)

		root, cache, err := leanvrf.RootAndCache(*seeds.VRF, testSlots)
		require.NoError(t, err)

		record := keys[account*KeyRecordSize : (account+1)*KeyRecordSize]
		state := states[account*testStateSize : (account+1)*testStateSize]

		assert.Equal(t, pubkeys[:36], record[:36], "account %d", account)
		assert.Equal(t, root[:], record[36:], "account %d", account)
		assert.Equal(t, append(root[:], cache...), state, "account %d", account)
	}

	assert.Equal(t, []string{"VRF key 3/3"}, messages(hook, ""))

	t.Run("resume", func(t *testing.T) {
		// A state that differs from what the key hashes to shows that the state of a
		// finished account is kept, and its root copied to the key file again.
		marked := append([]byte(nil), states...)
		marked[testStateSize] ^= 0xff
		require.NoError(t, os.WriteFile(stage.statePath(), marked, 0o644))
		require.NoError(t, os.WriteFile(stage.keyPath(), pubkeys, 0o644))

		_, err := stage.run(ctx, t)
		require.NoError(t, err)

		assert.Equal(t, marked, readFile(t, stage.statePath()))

		keysAfter := readFile(t, stage.keyPath())
		assert.Equal(t, marked[testStateSize:testStateSize+36], keysAfter[108:144])
		assert.Equal(t, keys[:108], keysAfter[:108])
		assert.Equal(t, keys[144:], keysAfter[144:])
	})

	t.Run("other slots", func(t *testing.T) {
		other := vrfStageRun{cfg: vrfStageConfig(t.TempDir())}
		other.cfg.VRFSlots = xmss.Range{First: 16, Last: 31}

		_, err := other.run(ctx, t)
		require.NoError(t, err)

		otherKeys := readFile(t, other.keyPath())
		assert.NotEqual(t, keys[36:72], otherKeys[36:72], "the root depends on the slots")
	})

	t.Run("cancelled", func(t *testing.T) {
		cancelled, cancel := context.WithCancel(ctx)
		cancel()

		idle := vrfStageRun{cfg: vrfStageConfig(t.TempDir())}

		hook, err := idle.run(cancelled, t)
		require.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, hook.AllEntries())
		assert.Empty(t, readFile(t, idle.statePath()))
	})
}
