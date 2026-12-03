package keygen

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/sirupsen/logrus"
	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tyler-smith/go-bip39"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	testMnemonic = "abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon about"
	testPassphrase = "TREZOR"

	// The seeds and the public key of account 0 of testMnemonic on chain 1, role
	// validator (m/5326/3600/1/0/0).
	testAccountSeed = "78897286a417216b2c8fed7023496767bff03e25ce194c3c8123ab1a93feaed1"
	testXMSSSeed    = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testVRFSeed     = "e5048c4e07939596458c5b78ce63143c8ba44d228254ab5d8e8325349d740b42"
	testPubkey      = "9023e9124c4c6a0af5f47af8c4d042dcb93c2341654d727c3d8ec48199d05b04"
	testPath        = "m/5326/3600/1/0/0"

	// testVRFRoot is the root of the VRF tree of testVRFSeed at testDepth.
	testVRFRoot = "7856f6b3338d626a3200dcf5f38e47a71c7363a8623123c64c551658cfec4e9a"

	testFingerprint = "7f975911eaca7091"

	testDepth         = 8
	testStateSize     = 36 + 32*testDepth
	testSubtreeHeight = 4
)

func testSeed() []byte {
	return bip39.NewSeed(testMnemonic, testPassphrase)
}

func mustHex32(t *testing.T, s string) [32]byte {
	t.Helper()

	b, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, b, 32)

	return [32]byte(b)
}

func readFile(t *testing.T, path string) []byte {
	t.Helper()

	data, err := os.ReadFile(path)
	require.NoError(t, err)

	return data
}

func requireXMSS(t *testing.T) {
	t.Helper()

	if !xmss.Supported {
		t.Skip("this build has no leanXMSS support")
	}
}

// referenceHasher hashes on the pure-Go implementation of the GPU kernel contract. It
// is a device hasher: it does not use the CPU as far as the generator is concerned.
func referenceHasher(index int) vrf.Hasher {
	info := gpu.Info{Backend: gpu.BackendCUDA, Index: index, Name: "reference"}

	return vrf.NewDeviceHasher(gputest.NewReferenceWorker(info, testSubtreeHeight))
}

// cancellingHasher hashes with the hasher it wraps and cancels a context when a given
// number of trees is hashed, counted over all hashers that share calls.
type cancellingHasher struct {
	vrf.Hasher

	calls  *atomic.Int64
	after  int64
	cancel context.CancelFunc
}

func (h *cancellingHasher) TreeState(
	ctx context.Context, seed [32]byte, depth int,
) (vrf.State, error) {
	state, err := h.Hasher.TreeState(ctx, seed, depth)

	if err == nil && h.calls.Add(1) == h.after {
		h.cancel()
	}

	return state, err
}

// messages returns the log lines that start with prefix, in the order they were logged.
func messages(hook *logrustest.Hook, prefix string) []string {
	entries := hook.AllEntries()
	out := make([]string, 0, len(entries))

	for _, entry := range entries {
		if strings.HasPrefix(entry.Message, prefix) {
			out = append(out, entry.Message)
		}
	}

	return out
}

func TestFileBase(t *testing.T) {
	seed := testSeed()

	tests := []struct {
		name    string
		seed    []byte
		chainID uint64
		role    erc8517.Role
		want    string
	}{
		{
			name: "validators", seed: seed, chainID: 1, role: erc8517.RoleValidator,
			want: testFingerprint + "-1-validator",
		},
		{
			name: "builders", seed: seed, chainID: 1, role: erc8517.RoleBuilder,
			want: testFingerprint + "-1-builder",
		},
		{
			name: "another chain", seed: seed, chainID: 560048, role: erc8517.RoleValidator,
			want: testFingerprint + "-560048-validator",
		},
		{
			// sha256("leanxmss-erc8517-keys")
			name: "empty seed", seed: nil, chainID: 1, role: erc8517.RoleValidator,
			want: "50841e4dfa24bf47-1-validator",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, FileBase(tt.seed, tt.chainID, tt.role))
		})
	}

	other := bip39.NewSeed(testMnemonic, "")
	assert.NotEqual(t, FileBase(seed, 1, erc8517.RoleValidator),
		FileBase(other, 1, erc8517.RoleValidator))

	// The seed is not what the name is made of.
	assert.NotContains(t, FileBase(seed, 1, erc8517.RoleValidator), hex.EncodeToString(seed[:8]))
}

func validConfig(outDir string) Config {
	return Config{
		Seed: testSeed(), ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 0, AccountMax: 2,
		OutDir: outDir, VRF: true, VRFDepth: testDepth, Keystores: true, XMSSCache: true,
		MaxParallel: 2,
	}
}

var invalidConfigs = []struct {
	name   string
	change func(cfg *Config)
	want   string
}{
	{
		name:   "empty account range",
		change: func(cfg *Config) { cfg.AccountMin, cfg.AccountMax = 2, 2 },
		want:   "empty account range [2, 2)",
	},
	{
		name:   "reversed account range",
		change: func(cfg *Config) { cfg.AccountMin, cfg.AccountMax = 3, 1 },
		want:   "empty account range [3, 1)",
	},
	{
		name:   "no accounts at all",
		change: func(cfg *Config) { cfg.AccountMin, cfg.AccountMax = 0, 0 },
		want:   "empty account range [0, 0)",
	},
	{
		name:   "max parallel of zero",
		change: func(cfg *Config) { cfg.MaxParallel = 0 },
		want:   "invalid max parallel 0: must be positive",
	},
	{
		name:   "negative max parallel",
		change: func(cfg *Config) { cfg.MaxParallel = -4 },
		want:   "invalid max parallel -4: must be positive",
	},
	{
		name:   "chain ID of zero",
		change: func(cfg *Config) { cfg.ChainID = 0 },
		want:   "chain ID 0 out of range [1, 2147483648)",
	},
	{
		name:   "chain ID that cannot be hardened",
		change: func(cfg *Config) { cfg.ChainID = 1 << 31 },
		want:   "chain ID 2147483648 out of range [1, 2147483648)",
	},
	{
		name:   "last account that cannot be hardened",
		change: func(cfg *Config) { cfg.AccountMax = 1<<31 + 1 },
		want:   "index 2147483648 out of range [0, 2147483648)",
	},
	{
		name:   "undefined role",
		change: func(cfg *Config) { cfg.Role = 2 },
		want:   "unsupported role 2",
	},
	{
		name:   "short seed",
		change: func(cfg *Config) { cfg.Seed = cfg.Seed[:15] },
		want:   "seed must be 16 to 64 bytes, got 15",
	},
	{
		name:   "no seed",
		change: func(cfg *Config) { cfg.Seed = nil },
		want:   "seed must be 16 to 64 bytes, got 0",
	},
	{
		name:   "negative VRF depth",
		change: func(cfg *Config) { cfg.VRFDepth = -1 },
		want:   "invalid VRF tree depth -1: must be between 1 and 31",
	},
	{
		name:   "VRF depth beyond the tree",
		change: func(cfg *Config) { cfg.VRFDepth = 32 },
		want:   "invalid VRF tree depth 32: must be between 1 and 31",
	},
	{
		name:   "VRF depth out of range for builders too",
		change: func(cfg *Config) { cfg.Role, cfg.VRFDepth = erc8517.RoleBuilder, 32 },
		want:   "invalid VRF tree depth 32: must be between 1 and 31",
	},
	{
		name:   "no output directory",
		change: func(cfg *Config) { cfg.OutDir = "" },
		want:   "no output directory",
	},
	{
		name: "the empty range is reported first",
		change: func(cfg *Config) {
			cfg.AccountMax, cfg.MaxParallel, cfg.ChainID, cfg.VRFDepth = 0, 0, 0, 99
		},
		want: "empty account range [0, 0)",
	},
}

func TestConfigValidate(t *testing.T) {
	for _, tt := range invalidConfigs {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig("out")
			tt.change(&cfg)

			require.EqualError(t, cfg.withDefaults().validate(), tt.want)
		})
	}

	valid := []struct {
		name      string
		change    func(cfg *Config)
		wantDepth int
	}{
		{name: "test config", change: func(*Config) {}, wantDepth: testDepth},
		{name: "default VRF depth", change: func(cfg *Config) { cfg.VRFDepth = 0 }, wantDepth: 31},
		{name: "smallest VRF depth", change: func(cfg *Config) { cfg.VRFDepth = 1 }, wantDepth: 1},
		{name: "full VRF depth", change: func(cfg *Config) { cfg.VRFDepth = 31 }, wantDepth: 31},
		{
			name:      "last account and chain there are",
			change:    func(cfg *Config) { cfg.AccountMin, cfg.AccountMax, cfg.ChainID = 1<<31-1, 1<<31, 1<<31-1 },
			wantDepth: testDepth,
		},
		{
			name:      "builders",
			change:    func(cfg *Config) { cfg.Role = erc8517.RoleBuilder },
			wantDepth: testDepth,
		},
		{
			name:      "one key at a time",
			change:    func(cfg *Config) { cfg.MaxParallel = 1 },
			wantDepth: testDepth,
		},
	}

	for _, tt := range valid {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig("out")
			tt.change(&cfg)

			cfg = cfg.withDefaults()
			require.NoError(t, cfg.validate())
			assert.Equal(t, tt.wantDepth, cfg.VRFDepth)
		})
	}
}

func TestConfigWithDefaultsCopiesTheSeed(t *testing.T) {
	cfg := validConfig("out")
	own := cfg.withDefaults()

	cfg.Seed[0] ^= 0xff

	assert.Equal(t, testSeed(), own.Seed)
}

func TestConfigWithVRF(t *testing.T) {
	tests := []struct {
		name string
		vrf  bool
		role erc8517.Role
		want bool
	}{
		{name: "validators with trees", vrf: true, role: erc8517.RoleValidator, want: true},
		{name: "validators without trees", vrf: false, role: erc8517.RoleValidator, want: false},
		{name: "builders have no tree", vrf: true, role: erc8517.RoleBuilder, want: false},
		{name: "builders without trees", vrf: false, role: erc8517.RoleBuilder, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, Config{VRF: tt.vrf, Role: tt.role}.withVRF())
		})
	}
}

func TestNew(t *testing.T) {
	log, _ := logrustest.NewNullLogger()
	out := filepath.Join(t.TempDir(), "out")

	if !xmss.Supported {
		gen, err := New(log, validConfig(out), nil)
		require.ErrorIs(t, err, xmss.ErrUnsupported)
		assert.Nil(t, gen)
		assert.NoDirExists(t, out)

		return
	}

	for _, tt := range invalidConfigs {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig(out)
			tt.change(&cfg)

			gen, err := New(log, cfg, nil)
			require.EqualError(t, err, tt.want)
			assert.Nil(t, gen)
		})
	}

	t.Run("nil hasher", func(t *testing.T) {
		gen, err := New(log, validConfig(out), []vrf.Hasher{referenceHasher(0), nil})
		require.EqualError(t, err, "a VRF hasher is nil")
		assert.Nil(t, gen)
	})

	t.Run("valid config", func(t *testing.T) {
		for _, hashers := range [][]vrf.Hasher{nil, {}, {referenceHasher(0), vrf.NewCPUHasher()}} {
			gen, err := New(log, validConfig(out), hashers)
			require.NoError(t, err)
			assert.NotNil(t, gen)
		}
	})

	// New only validates: the files are made by Run.
	assert.NoDirExists(t, out)
}

// TestGenerateKeys generates the keys of validators with every output there is, on
// the CPU hasher the generator makes for itself, then resumes the run with one more
// account, and generates the key of a builder.
func TestGenerateKeys(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()
	seed := testSeed()
	out := filepath.Join(t.TempDir(), "out") // Run creates it
	cfg := validConfig(out)
	log, hook := logrustest.NewNullLogger()

	gen, err := New(log, cfg, nil)
	require.NoError(t, err)

	res, err := gen.Run(ctx)
	require.NoError(t, err)

	base := filepath.Join(out, testFingerprint+"-1-validator")
	require.Equal(t, &Result{KeyFile: base + ".bin"}, res)

	keys := readFile(t, base+".bin")
	states := readFile(t, base+".vrf")
	caches := readFile(t, base+".xmss")
	pubHex := "0x" + testPubkey
	keystorePath := filepath.Join(out, "keys", pubHex, "voting-keystore.json")
	secretPath := filepath.Join(out, "secrets", pubHex)
	keystoreJSON := readFile(t, keystorePath)
	password := readFile(t, secretPath)

	t.Run("key file", func(t *testing.T) {
		require.Len(t, keys, 2*KeyRecordSize)
		assert.Equal(t, testPubkey, hex.EncodeToString(keys[:32]))
		assert.NotEqual(t, make([]byte, 32), keys[64:96])
		assert.NotEqual(t, keys[:32], keys[64:96])
	})

	t.Run("VRF states", func(t *testing.T) {
		require.Len(t, states, 2*testStateSize)

		root, err := vrf.Node(ctx, mustHex32(t, testVRFSeed), testDepth, 0)
		require.NoError(t, err)

		assert.Equal(t, root[:], keys[32:64])
		assert.Equal(t, root[:], states[:32])

		want, err := vrf.ComputeState(ctx, mustHex32(t, testVRFSeed), testDepth)
		require.NoError(t, err)
		assert.Equal(t, want.Record(), states[:testStateSize])

		assert.Equal(t, keys[96:128], states[testStateSize:testStateSize+32])
		assert.NotEqual(t, make([]byte, 32), keys[96:128])
	})

	t.Run("tree caches", func(t *testing.T) {
		require.Len(t, caches, 2*xmss.CacheSize)
		require.NoError(t, xmss.VerifyCache(
			mustHex32(t, testXMSSSeed), [32]byte(keys[:32]), caches[:xmss.CacheSize]))
	})

	t.Run("keystore", func(t *testing.T) {
		accountSeed, err := erc8519.Decrypt(keystoreJSON, password)
		require.NoError(t, err)
		assert.Equal(t, testAccountSeed, hex.EncodeToString(accountSeed[:]))

		var parsed erc8519.Keystore

		require.NoError(t, json.Unmarshal(keystoreJSON, &parsed))
		assert.Equal(t, testPath, parsed.Path)
		assert.Equal(t, testPubkey, parsed.Pubkey)

		// One keystore and one password per account.
		for _, dir := range []string{"keys", "secrets"} {
			entries, err := os.ReadDir(filepath.Join(out, dir))
			require.NoError(t, err)
			assert.Len(t, entries, 2, dir)
		}

		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keys[64:96]),
			"voting-keystore.json"))
	})

	t.Run("log", func(t *testing.T) {
		entries := hook.AllEntries()
		require.NotEmpty(t, entries)

		secrets := []string{
			hex.EncodeToString(seed), testAccountSeed, testXMSSSeed, testVRFSeed, string(password),
			testMnemonic,
		}

		for _, entry := range entries {
			assert.Equal(t, "keygen", entry.Data["package"])
			assert.Equal(t, logrus.InfoLevel, entry.Level)

			line, err := entry.String()
			require.NoError(t, err)

			for _, secret := range secrets {
				assert.NotContains(t, line, secret)
			}
		}

		// A hasher that uses the CPU waits for the leanXMSS keys: the last key is
		// logged before the first tree.
		require.Len(t, entries, 3)
		assert.Equal(t, "leanXMSS public key 2/2", entries[0].Message)
		assert.Regexp(t, `^VRF tree of account 0: root 0x`+hex.EncodeToString(keys[32:64])+
			`, [0-9.]+m?s per tree, at most [0-9hm]+s left for 1 accounts$`, entries[1].Message)
		assert.Regexp(t, `^VRF tree of account 1: root 0x`+hex.EncodeToString(keys[96:128])+
			`, [0-9.]+m?s per tree, at most 0s left for 0 accounts$`, entries[2].Message)
	})

	t.Run("second run", func(t *testing.T) {
		// A state that differs from what the tree hashes to shows that the state of
		// a finished account is kept, not hashed again.
		marked := append([]byte(nil), states...)
		marked[testStateSize] ^= 0xff
		require.NoError(t, os.WriteFile(base+".vrf", marked, 0o644))

		hook.Reset()

		more := cfg
		more.AccountMax = 3

		gen, err := New(log, more, nil)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)
		require.Equal(t, base+".bin", res.KeyFile)

		keysAfter := readFile(t, base+".bin")
		statesAfter := readFile(t, base+".vrf")

		require.Len(t, keysAfter, 3*KeyRecordSize)
		assert.Equal(t, marked[testStateSize], keysAfter[64+32])
		assert.Equal(t, marked[testStateSize:testStateSize+32], keysAfter[96:128])
		assert.Equal(t, keys[:96], keysAfter[:96])

		require.Len(t, statesAfter, 3*testStateSize)
		assert.Equal(t, marked, statesAfter[:2*testStateSize])
		assert.Equal(t, keysAfter[160:192], statesAfter[2*testStateSize:2*testStateSize+32])
		assert.NotEqual(t, make([]byte, 64), keysAfter[128:192])

		// The keystores and the passwords of the first run are kept.
		assert.Equal(t, keystoreJSON, readFile(t, keystorePath))
		assert.Equal(t, password, readFile(t, secretPath))
		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keysAfter[128:160]),
			"voting-keystore.json"))

		cachesAfter := readFile(t, base+".xmss")
		require.Len(t, cachesAfter, 3*xmss.CacheSize)
		assert.Equal(t, caches, cachesAfter[:2*xmss.CacheSize])

		// Only the tree of the new account was hashed.
		assert.Equal(t, []string{"leanXMSS public key 3/3"}, messages(hook, "leanXMSS"))
		assert.Len(t, messages(hook, "VRF tree of account"), 1)
		assert.Len(t, messages(hook, "VRF tree of account 2: root 0x"+
			hex.EncodeToString(keysAfter[160:192])), 1)
	})

	t.Run("builders", func(t *testing.T) {
		hook.Reset()

		builders := Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleBuilder, AccountMin: 0, AccountMax: 1,
			OutDir: out, VRF: true, VRFDepth: testDepth, Keystores: false, MaxParallel: 1,
		}

		// Builders have no VRF tree: a hasher that cannot hash is not asked to.
		closed := referenceHasher(0)
		require.NoError(t, closed.Close())

		gen, err := New(log, builders, []vrf.Hasher{closed})
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)

		builderBase := filepath.Join(out, testFingerprint+"-1-builder")
		require.Equal(t, builderBase+".bin", res.KeyFile)

		assert.NoFileExists(t, builderBase+".vrf")
		assert.NoFileExists(t, builderBase+".xmss")

		builderKeys := readFile(t, builderBase+".bin")
		require.Len(t, builderKeys, KeyRecordSize)
		assert.Equal(t, make([]byte, 32), builderKeys[32:])
		assert.NotEqual(t, make([]byte, 32), builderKeys[:32])
		assert.NotEqual(t, keys[:32], builderKeys[:32])

		assert.NoDirExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(builderKeys[:32])))
		assert.Equal(t, []string{"leanXMSS public key 1/1"}, messages(hook, ""))
	})
}

// TestGenerateKeysWithGPU generates keys with device hashers, which hash the VRF
// trees while the leanXMSS keys are built, and compares them with the keys of a run
// on the CPU.
func TestGenerateKeysWithGPU(t *testing.T) {
	requireXMSS(t)

	seed := testSeed()
	log, _ := logrustest.NewNullLogger()

	config := func(out string) Config {
		return Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 1, AccountMax: 4,
			OutDir: out, VRF: true, VRFDepth: testDepth, MaxParallel: 2,
		}
	}

	run := func(t *testing.T, ctx context.Context, cfg Config, hashers []vrf.Hasher) error {
		t.Helper()

		gen, err := New(log, cfg, hashers)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		if err != nil {
			require.Nil(t, res)

			return err
		}

		require.Equal(t, filepath.Join(cfg.OutDir, testFingerprint+"-1-validator.bin"), res.KeyFile)

		return nil
	}

	files := func(t *testing.T, out string) (keys, states []byte) {
		t.Helper()

		base := filepath.Join(out, testFingerprint+"-1-validator")

		return readFile(t, base+".bin"), readFile(t, base+".vrf")
	}

	cpuOut := t.TempDir()
	require.NoError(t, run(t, context.Background(), config(cpuOut), nil))

	cpuKeys, cpuStates := files(t, cpuOut)

	t.Run("cpu", func(t *testing.T) {
		// The files are indexed by account: account 0 is not in the range.
		require.Len(t, cpuKeys, 4*KeyRecordSize)
		require.Len(t, cpuStates, 4*testStateSize)
		assert.Equal(t, make([]byte, KeyRecordSize), cpuKeys[:KeyRecordSize])
		assert.Equal(t, make([]byte, testStateSize), cpuStates[:testStateSize])

		for account := 1; account < 4; account++ {
			record := cpuKeys[account*KeyRecordSize : (account+1)*KeyRecordSize]

			assert.NotEqual(t, make([]byte, 32), record[:32], "public key of account %d", account)
			assert.NotEqual(t, make([]byte, 32), record[32:], "vrf root of account %d", account)
			assert.Equal(t, record[32:], cpuStates[account*testStateSize:account*testStateSize+32])
		}

		// No keystores and no tree caches were asked for.
		assert.NoDirExists(t, filepath.Join(cpuOut, "keys"))
		assert.NoFileExists(t, filepath.Join(cpuOut, testFingerprint+"-1-validator.xmss"))
	})

	t.Run("two devices", func(t *testing.T) {
		out := t.TempDir()
		hashers := []vrf.Hasher{referenceHasher(0), referenceHasher(1)}

		require.NoError(t, run(t, context.Background(), config(out), hashers))

		gpuKeys, gpuStates := files(t, out)

		require.Len(t, gpuKeys, 4*KeyRecordSize)
		assert.Equal(t, cpuKeys, gpuKeys)
		assert.Equal(t, cpuStates, gpuStates)
		assert.NotEqual(t, make([]byte, 32), gpuKeys[64:96])
		assert.NotEqual(t, make([]byte, 32), gpuKeys[96:128])

		// The generator closes none of the hashers: a closed one hashes no tree.
		for _, hasher := range hashers {
			state, err := hasher.TreeState(context.Background(), mustHex32(t, testVRFSeed), testDepth)
			require.NoError(t, err)
			assert.NotEqual(t, [32]byte{}, state.Root)
			require.NoError(t, hasher.Close())
		}
	})

	t.Run("cancelled and resumed", func(t *testing.T) {
		out := t.TempDir()
		cfg := config(out)
		cfg.MaxParallel = 1

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		hasher := &cancellingHasher{
			Hasher: referenceHasher(0), calls: &atomic.Int64{}, after: 1, cancel: cancel,
		}

		err := run(t, ctx, cfg, []vrf.Hasher{hasher})
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, context.Canceled, err)

		// What was written is kept: the tree that was hashed when the run stopped.
		keys, states := files(t, out)

		require.Len(t, states, 2*testStateSize)
		assert.Equal(t, cpuStates[:2*testStateSize], states)
		require.GreaterOrEqual(t, len(keys), 2*KeyRecordSize)
		assert.Equal(t, cpuKeys[96:128], keys[96:128])

		// The device hashed while the keys were built, so the run stopped long before
		// the last of the three keys, built one at a time, was started.
		require.Less(t, len(keys), 4*KeyRecordSize)

		// A cancelled context stays cancelled: nothing is added.
		require.Equal(t, context.Canceled, run(t, ctx, cfg, []vrf.Hasher{hasher}))

		// Another run completes it.
		require.NoError(t, run(t, context.Background(), cfg, []vrf.Hasher{hasher}))

		keys, states = files(t, out)

		assert.Equal(t, cpuKeys, keys)
		assert.Equal(t, cpuStates, states)

		// One tree in the cancelled run, two in the one that completed it.
		assert.EqualValues(t, 3, hasher.calls.Load())
	})

	t.Run("failing device", func(t *testing.T) {
		out := t.TempDir()

		closed := referenceHasher(3)
		require.NoError(t, closed.Close())

		err := run(t, context.Background(), config(out), []vrf.Hasher{closed})
		require.EqualError(t, err, "failed to hash the VRF tree of account 1 on cuda:3 (reference): "+
			"the reference worker is closed")

		_, states := files(t, out)
		assert.Empty(t, states)
	})
}
