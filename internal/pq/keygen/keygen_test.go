package keygen

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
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

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	testMnemonic = "abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon about"
	testPassphrase = "TREZOR"

	// The seeds of account 0 of testMnemonic on chain 1, role validator
	// (m/5326/3600/1/0/0), and its leanXMSS public key over testLeaves.
	testAccountSeed = "78897286a417216b2c8fed7023496767bff03e25ce194c3c8123ab1a93feaed1"
	testXMSSSeed    = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testVRFSeed     = "e5048c4e07939596458c5b78ce63143c8ba44d228254ab5d8e8325349d740b42"
	testPubkey      = "a7bf79c61f70c4fa58f1ada34499a949a72a7b582800e8e0ff40c6fe75454b44d343a50f126e1d06"
	testPath        = "m/5326/3600/1/0/0"

	testFingerprint = "7f975911eaca7091"

	// The sizes of the records of keys over testLeaves and testSlots: a tree cache of
	// one node, and a VRF root with a cache of 16 nodes.
	testCacheSize = 8 + 20
	testStateSize = 40 + 8 + 16*40

	// testParams is the parameters file of keys over testLeaves and testSlots.
	testParams = `{"leanvm":"0.24","xmss_leaves":"0:15","vrf_slots":"0:255"}` + "\n"
)

// The ranges the keys of the tests are built over: small ones, built in no time.
var (
	testLeaves = pq.Range{First: 0, Last: 15}
	testSlots  = pq.Range{First: 0, Last: 255}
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

// deviceHasher is a hasher as the generator sees a GPU: it hashes the keys the CPU
// hashes, but does not use the CPU as far as the generator is concerned. Once closed
// it fails every key.
type deviceHasher struct {
	index  int
	closed atomic.Bool
}

var _ vrf.Hasher = (*deviceHasher)(nil)

// errHasherClosed is the error of a closed deviceHasher.
var errHasherClosed = errors.New("the device is closed")

func referenceHasher(index int) vrf.Hasher {
	return &deviceHasher{index: index}
}

func (h *deviceHasher) Name() string {
	return fmt.Sprintf("cuda:%d (reference)", h.index)
}

func (*deviceHasher) UsesCPU() bool {
	return false
}

func (h *deviceHasher) Key(ctx context.Context, seed [32]byte, slots pq.Range) (vrf.Key, error) {
	if h.closed.Load() {
		return vrf.Key{}, errHasherClosed
	}

	return vrf.ComputeKey(ctx, seed, slots)
}

func (h *deviceHasher) Close() error {
	h.closed.Store(true)

	return nil
}

// cancellingHasher hashes with the hasher it wraps and cancels a context when a given
// number of keys is hashed, counted over all hashers that share calls.
type cancellingHasher struct {
	vrf.Hasher

	calls  *atomic.Int64
	after  int64
	cancel context.CancelFunc
}

func (h *cancellingHasher) Key(
	ctx context.Context, seed [32]byte, slots pq.Range,
) (vrf.Key, error) {
	key, err := h.Hasher.Key(ctx, seed, slots)

	if err == nil && h.calls.Add(1) == h.after {
		h.cancel()
	}

	return key, err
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
		OutDir: outDir, Leaves: testLeaves, VRF: true, VRFSlots: testSlots, Keystores: true,
		XMSSCache: true, MaxParallel: 2,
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
		name:   "reversed leaves",
		change: func(cfg *Config) { cfg.Leaves = pq.Range{First: 16, Last: 15} },
		want:   "invalid leanXMSS leaves: bad range 16:15: the last index is before the first",
	},
	{
		name:   "reversed slots",
		change: func(cfg *Config) { cfg.VRFSlots = pq.Range{First: 2, Last: 1} },
		want:   "invalid VRF slots: bad range 2:1: the last index is before the first",
	},
	{
		name:   "no output directory",
		change: func(cfg *Config) { cfg.OutDir = "" },
		want:   "no output directory",
	},
	{
		name: "the empty range is reported first",
		change: func(cfg *Config) {
			cfg.AccountMax, cfg.MaxParallel, cfg.ChainID = 0, 0, 0
			cfg.Leaves = pq.Range{First: 1}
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
		name   string
		change func(cfg *Config)
	}{
		{name: "test config", change: func(*Config) {}},
		{name: "one leaf and one slot", change: func(cfg *Config) {
			cfg.Leaves, cfg.VRFSlots = pq.Range{First: 5, Last: 5}, pq.Range{First: 9, Last: 9}
		}},
		{name: "full ranges", change: func(cfg *Config) {
			cfg.Leaves, cfg.VRFSlots = pq.FullRange, pq.FullRange
		}},
		{name: "last account and chain there are", change: func(cfg *Config) {
			cfg.AccountMin, cfg.AccountMax, cfg.ChainID = 1<<31-1, 1<<31, 1<<31-1
		}},
		{name: "builders", change: func(cfg *Config) { cfg.Role = erc8517.RoleBuilder }},
		{name: "the slots of builders are not looked at", change: func(cfg *Config) {
			cfg.Role, cfg.VRFSlots = erc8517.RoleBuilder, pq.Range{First: 2, Last: 1}
		}},
		{name: "no slots without VRF keys", change: func(cfg *Config) {
			cfg.VRF, cfg.VRFSlots = false, pq.Range{First: 2, Last: 1}
		}},
		{name: "one key at a time", change: func(cfg *Config) { cfg.MaxParallel = 1 }},
	}

	for _, tt := range valid {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig("out")
			tt.change(&cfg)

			require.NoError(t, cfg.withDefaults().validate())
		})
	}
}

func TestConfigParams(t *testing.T) {
	cfg := validConfig("out")
	assert.Equal(t, Params{LeanVM: LeanVM, XMSSLeaves: "0:15", VRFSlots: "0:255"}, cfg.params())

	cfg.Leaves, cfg.VRFSlots = pq.FullRange, pq.FullRange
	assert.Equal(t, Params{LeanVM: LeanVM, XMSSLeaves: "full", VRFSlots: "full"}, cfg.params())

	// Accounts without a VRF key have no slots.
	cfg.VRF = false
	assert.Equal(t, Params{LeanVM: LeanVM, XMSSLeaves: "full"}, cfg.params())

	cfg.VRF, cfg.Role = true, erc8517.RoleBuilder
	assert.Equal(t, Params{LeanVM: LeanVM, XMSSLeaves: "full"}, cfg.params())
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
		{name: "validators with keys", vrf: true, role: erc8517.RoleValidator, want: true},
		{name: "validators without keys", vrf: false, role: erc8517.RoleValidator, want: false},
		{name: "builders have no key", vrf: true, role: erc8517.RoleBuilder, want: false},
		{name: "builders without keys", vrf: false, role: erc8517.RoleBuilder, want: false},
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
		gen, err := New(log, validConfig(out), nil, nil)
		require.ErrorIs(t, err, xmss.ErrUnsupported)
		assert.Nil(t, gen)
		assert.NoDirExists(t, out)

		return
	}

	for _, tt := range invalidConfigs {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig(out)
			tt.change(&cfg)

			gen, err := New(log, cfg, nil, nil)
			require.EqualError(t, err, tt.want)
			assert.Nil(t, gen)
		})
	}

	t.Run("nil hasher", func(t *testing.T) {
		gen, err := New(log, validConfig(out), []vrf.Hasher{referenceHasher(0), nil}, nil)
		require.EqualError(t, err, "a VRF hasher is nil")
		assert.Nil(t, gen)
	})

	t.Run("nil builder", func(t *testing.T) {
		gen, err := New(log, validConfig(out), nil, []xmss.Builder{xmss.NewCPUBuilder(), nil})
		require.EqualError(t, err, "a leanXMSS builder is nil")
		assert.Nil(t, gen)
	})

	t.Run("valid config", func(t *testing.T) {
		for _, hashers := range [][]vrf.Hasher{nil, {}, {referenceHasher(0), vrf.NewCPUHasher()}} {
			gen, err := New(log, validConfig(out), hashers, nil)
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

	gen, err := New(log, cfg, nil, nil)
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

	t.Run("parameters", func(t *testing.T) {
		assert.Equal(t, testParams, string(readFile(t, base+".json")))
	})

	t.Run("key file", func(t *testing.T) {
		require.Len(t, keys, 2*KeyRecordSize)
		assert.Equal(t, testPubkey, hex.EncodeToString(keys[:40]))
		assert.NotEqual(t, make([]byte, 40), keys[80:120])
		assert.NotEqual(t, keys[:40], keys[80:120])
	})

	t.Run("VRF states", func(t *testing.T) {
		require.Len(t, states, 2*testStateSize)

		want, err := vrf.ComputeKey(ctx, mustHex32(t, testVRFSeed), testSlots)
		require.NoError(t, err)

		assert.Equal(t, want.Root[:], keys[40:80])
		assert.Equal(t, want.Root[:], states[:40])
		assert.Equal(t, want.Cache, states[40:testStateSize])

		assert.Equal(t, keys[120:160], states[testStateSize:testStateSize+40])
		assert.NotEqual(t, make([]byte, 40), keys[120:160])
	})

	t.Run("tree caches", func(t *testing.T) {
		require.Equal(t, testCacheSize, xmss.CacheSize(testLeaves))
		require.Len(t, caches, 2*testCacheSize)
		require.NoError(t, xmss.VerifyCache(
			mustHex32(t, testXMSSSeed), [40]byte(keys[:40]), caches[:testCacheSize]))
	})

	t.Run("keystore", func(t *testing.T) {
		accountSeed, err := erc8519.Decrypt(keystoreJSON, password, testLeaves)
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

		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keys[80:120]),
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
		// logged before the first VRF key.
		require.Len(t, entries, 3)
		assert.Equal(t, "leanXMSS public key 2/2", entries[0].Message)
		assert.Regexp(t, `^VRF key of account 0: root 0x`+hex.EncodeToString(keys[40:80])+
			`, [0-9.]+m?s per key, at most [0-9hm]+s left for 1 accounts$`, entries[1].Message)
		assert.Regexp(t, `^VRF key of account 1: root 0x`+hex.EncodeToString(keys[120:160])+
			`, [0-9.]+m?s per key, at most 0s left for 0 accounts$`, entries[2].Message)
	})

	t.Run("second run", func(t *testing.T) {
		// A state and a public key that differ from what the keys hash to show that
		// what is stored of a finished account is kept, not built again.
		marked := append([]byte(nil), states...)
		marked[testStateSize] ^= 0xff
		require.NoError(t, os.WriteFile(base+".vrf", marked, 0o644))

		markedCaches := append([]byte(nil), caches...)
		markedCaches[testCacheSize+8] ^= 0xff
		require.NoError(t, os.WriteFile(base+".xmss", markedCaches, 0o644))

		hook.Reset()

		more := cfg
		more.AccountMax = 3

		gen, err := New(log, more, nil, nil)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)
		require.Equal(t, base+".bin", res.KeyFile)

		keysAfter := readFile(t, base+".bin")
		statesAfter := readFile(t, base+".vrf")

		require.Len(t, keysAfter, 3*KeyRecordSize)
		assert.Equal(t, marked[testStateSize], keysAfter[80+40])
		assert.Equal(t, marked[testStateSize:testStateSize+40], keysAfter[120:160])
		assert.Equal(t, keys[:120], keysAfter[:120])

		require.Len(t, statesAfter, 3*testStateSize)
		assert.Equal(t, marked, statesAfter[:2*testStateSize])
		assert.Equal(t, keysAfter[200:240], statesAfter[2*testStateSize:2*testStateSize+40])
		assert.NotEqual(t, make([]byte, 80), keysAfter[160:240])

		// The keystores and the passwords of the first run are kept.
		assert.Equal(t, keystoreJSON, readFile(t, keystorePath))
		assert.Equal(t, password, readFile(t, secretPath))
		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keysAfter[160:200]),
			"voting-keystore.json"))

		cachesAfter := readFile(t, base+".xmss")
		require.Len(t, cachesAfter, 3*testCacheSize)
		assert.Equal(t, markedCaches, cachesAfter[:2*testCacheSize])

		assert.Equal(t, testParams, string(readFile(t, base+".json")))

		// Only the VRF key of the new account was hashed.
		assert.Equal(t, []string{"leanXMSS public key 3/3"}, messages(hook, "leanXMSS"))
		assert.Len(t, messages(hook, "VRF key of account"), 1)
		assert.Len(t, messages(hook, "VRF key of account 2: root 0x"+
			hex.EncodeToString(keysAfter[200:240])), 1)
	})

	t.Run("other ranges", func(t *testing.T) {
		before := readFile(t, base+".bin")

		for _, change := range []func(cfg *Config){
			func(cfg *Config) { cfg.Leaves = pq.Range{First: 0, Last: 16} },
			func(cfg *Config) { cfg.VRFSlots = pq.Range{First: 1, Last: 255} },
			func(cfg *Config) { cfg.VRF = false },
		} {
			other := cfg
			change(&other)

			gen, err := New(log, other, nil, nil)
			require.NoError(t, err)

			res, err := gen.Run(ctx)
			require.ErrorContains(t, err,
				"keys over other ranges are other keys, use another output directory")
			require.ErrorContains(t, err, `has leanXMSS leaves "0:15" and VRF slots "0:255"`)
			assert.Nil(t, res)
		}

		// Nothing was written.
		assert.Equal(t, before, readFile(t, base+".bin"))
		assert.Equal(t, testParams, string(readFile(t, base+".json")))
	})

	t.Run("files of an earlier version", func(t *testing.T) {
		// Key files without the parameters file, which this version always writes:
		// their records have other sizes and are not taken for keys.
		for _, ext := range []string{".bin", ".vrf", ".xmss"} {
			old := t.TempDir()
			oldBase := filepath.Join(old, testFingerprint+"-1-validator")

			require.NoError(t, os.WriteFile(oldBase+ext, make([]byte, 4096), 0o644))

			gen, err := New(log, validConfig(old), nil, nil)
			require.NoError(t, err)

			res, err := gen.Run(ctx)
			require.EqualError(t, err, oldBase+ext+" is there without "+oldBase+".json: its keys "+
				"are not those of leanVM 0.24, written by an earlier version of this tool, "+
				"use another output directory")
			assert.Nil(t, res)

			assert.NoFileExists(t, oldBase+".json")
			assert.Len(t, readFile(t, oldBase+ext), 4096)
			assert.NoDirExists(t, filepath.Join(old, "keys"))
		}
	})

	t.Run("files of leanVM 0.23", func(t *testing.T) {
		// The parameters file of leanVM 0.23 names no release: its keys are not
		// completed.
		old := t.TempDir()
		oldBase := filepath.Join(old, testFingerprint+"-1-validator")
		oldParams := `{"xmss_leaves":"0:15","vrf_slots":"0:255"}` + "\n"

		require.NoError(t, os.WriteFile(oldBase+".json", []byte(oldParams), 0o644))
		require.NoError(t, os.WriteFile(oldBase+".bin", make([]byte, 4096), 0o644))

		gen, err := New(log, validConfig(old), nil, nil)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.EqualError(t, err, oldBase+".json is of keys of leanVM 0.23, which are not those "+
			"of leanVM 0.24: make the keys again in another output directory")
		assert.Nil(t, res)

		assert.Equal(t, oldParams, string(readFile(t, oldBase+".json")))
		assert.Len(t, readFile(t, oldBase+".bin"), 4096)
		assert.NoDirExists(t, filepath.Join(old, "keys"))
	})

	t.Run("builders", func(t *testing.T) {
		hook.Reset()

		builders := Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleBuilder, AccountMin: 0, AccountMax: 1,
			OutDir: out, Leaves: testLeaves, VRF: true, VRFSlots: testSlots, Keystores: false,
			MaxParallel: 1,
		}

		// Builders have no VRF key: a hasher that cannot hash is not asked to.
		closed := referenceHasher(0)
		require.NoError(t, closed.Close())

		gen, err := New(log, builders, []vrf.Hasher{closed}, nil)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)

		builderBase := filepath.Join(out, testFingerprint+"-1-builder")
		require.Equal(t, builderBase+".bin", res.KeyFile)

		assert.NoFileExists(t, builderBase+".vrf")
		assert.NoFileExists(t, builderBase+".xmss")

		builderKeys := readFile(t, builderBase+".bin")
		require.Len(t, builderKeys, KeyRecordSize)
		assert.Equal(t, make([]byte, 40), builderKeys[40:])
		assert.NotEqual(t, make([]byte, 40), builderKeys[:40])
		assert.NotEqual(t, keys[:40], builderKeys[:40])

		// The parameters of builders have no slots.
		assert.Equal(t, `{"leanvm":"0.24","xmss_leaves":"0:15"}`+"\n", string(readFile(t, builderBase+".json")))

		assert.NoDirExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(builderKeys[:40])))
		assert.Equal(t, []string{"leanXMSS public key 1/1"}, messages(hook, ""))
	})
}

// TestGenerateKeysWithGPU generates keys with device hashers, which hash the VRF
// keys while the leanXMSS keys are built, and compares them with the keys of a run
// on the CPU.
func TestGenerateKeysWithGPU(t *testing.T) {
	requireXMSS(t)

	seed := testSeed()
	log, _ := logrustest.NewNullLogger()

	config := func(out string) Config {
		return Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleValidator, AccountMin: 1, AccountMax: 4,
			OutDir: out, Leaves: testLeaves, VRF: true, VRFSlots: testSlots, MaxParallel: 2,
		}
	}

	run := func(t *testing.T, ctx context.Context, cfg Config, hashers []vrf.Hasher) error {
		t.Helper()

		gen, err := New(log, cfg, hashers, nil)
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

			assert.NotEqual(t, make([]byte, 40), record[:40], "public key of account %d", account)
			assert.NotEqual(t, make([]byte, 40), record[40:], "vrf root of account %d", account)
			assert.Equal(t, record[40:], cpuStates[account*testStateSize:account*testStateSize+40])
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

		// With builders the leanXMSS keys are hashed like on a GPU: the same keys.
		builtOut := t.TempDir()
		builtCfg := config(builtOut)

		gen, err := New(log, builtCfg, []vrf.Hasher{referenceHasher(2)},
			[]xmss.Builder{xmss.NewCPUBuilder()})
		require.NoError(t, err)

		_, err = gen.Run(context.Background())
		require.NoError(t, err)

		builtKeys, builtStates := files(t, builtOut)
		assert.Equal(t, cpuKeys, builtKeys)
		assert.Equal(t, cpuStates, builtStates)

		require.Len(t, gpuKeys, 4*KeyRecordSize)
		assert.Equal(t, cpuKeys, gpuKeys)
		assert.Equal(t, cpuStates, gpuStates)
		assert.NotEqual(t, make([]byte, 40), gpuKeys[80:120])
		assert.NotEqual(t, make([]byte, 40), gpuKeys[120:160])

		// The generator closes none of the hashers: a closed one hashes no key.
		for _, hasher := range hashers {
			key, err := hasher.Key(context.Background(), mustHex32(t, testVRFSeed), testSlots)
			require.NoError(t, err)
			assert.NotEqual(t, vrf.Value{}, key.Root)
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

		// What was written is kept: the key that was hashed when the run stopped.
		keys, states := files(t, out)

		require.Len(t, states, 2*testStateSize)
		assert.Equal(t, cpuStates[:2*testStateSize], states)
		require.GreaterOrEqual(t, len(keys), 2*KeyRecordSize)
		assert.Equal(t, cpuKeys[120:160], keys[120:160])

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

		// One key in the cancelled run, two in the one that completed it.
		assert.EqualValues(t, 3, hasher.calls.Load())
	})

	t.Run("failing device", func(t *testing.T) {
		out := t.TempDir()

		closed := referenceHasher(3)
		require.NoError(t, closed.Close())

		err := run(t, context.Background(), config(out), []vrf.Hasher{closed})
		require.EqualError(t, err, "failed to hash the VRF key of account 1 on cuda:3 (reference): "+
			"the device is closed")

		_, states := files(t, out)
		assert.Empty(t, states)
	})
}
