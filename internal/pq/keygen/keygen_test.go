package keygen

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tyler-smith/go-bip39"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	testMnemonic = "abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon abandon abandon about"
	testPassphrase = "TREZOR"

	// The seeds of account 0 of testMnemonic on chain 1, role validator
	// (m/5326/3600/1/0/0), and its public key over testLeaves.
	testAccountSeed = "78897286a417216b2c8fed7023496767bff03e25ce194c3c8123ab1a93feaed1"
	testXMSSSeed    = "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e"
	testVRFSeed     = "e5048c4e07939596458c5b78ce63143c8ba44d228254ab5d8e8325349d740b42"
	testPubkey      = "eda7887e252e0ac24496efa34f3c18c114bbfc26aaa7f6f59ae068728855cde9f690a569"
	testPath        = "m/5326/3600/1/0/0"

	testFingerprint = "7f975911eaca7091"

	// The sizes of the leanXMSS tree cache over testLeaves and of the VRF state record,
	// a root and a cache, over testSlots.
	testCacheSize = 26
	testStateSize = leanvrf.RootSize + 152
)

var (
	testLeaves = xmss.Range{First: 0, Last: 15}
	testSlots  = xmss.Range{First: 0, Last: 15}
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

func mustPubkey(t *testing.T, s string) [xmss.PublicKeySize]byte {
	t.Helper()

	b, err := hex.DecodeString(s)
	require.NoError(t, err)
	require.Len(t, b, xmss.PublicKeySize)

	return [xmss.PublicKeySize]byte(b)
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
		name:   "reversed leanXMSS leaves",
		change: func(cfg *Config) { cfg.Leaves = xmss.Range{First: 9, Last: 3} },
		want:   "invalid leanXMSS leaves: bad range 9:3: the last index is before the first",
	},
	{
		name:   "reversed VRF slots",
		change: func(cfg *Config) { cfg.VRFSlots = xmss.Range{First: 9, Last: 3} },
		want:   "invalid VRF slots: bad range 9:3: the last index is before the first",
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
		{name: "one leaf", change: func(cfg *Config) { cfg.Leaves = xmss.Range{} }},
		{name: "full ranges", change: func(cfg *Config) { cfg.Leaves, cfg.VRFSlots = xmss.FullRange, xmss.FullRange }},
		{
			name:   "last account and chain there are",
			change: func(cfg *Config) { cfg.AccountMin, cfg.AccountMax, cfg.ChainID = 1<<31-1, 1<<31, 1<<31-1 },
		},
		{name: "builders", change: func(cfg *Config) { cfg.Role = erc8517.RoleBuilder }},
		{
			name: "the VRF slots of accounts without a VRF key are not looked at",
			change: func(cfg *Config) {
				cfg.Role, cfg.VRFSlots = erc8517.RoleBuilder, xmss.Range{First: 9, Last: 3}
			},
		},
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

func TestConfigParams(t *testing.T) {
	cfg := validConfig("out")
	assert.Equal(t, Params{XMSSLeaves: "0:15", VRFSlots: "0:15"}, cfg.params())

	cfg.Leaves, cfg.VRFSlots = xmss.FullRange, xmss.Range{First: 4, Last: 9}
	assert.Equal(t, Params{XMSSLeaves: "full", VRFSlots: "4:9"}, cfg.params())

	cfg.VRF = false
	assert.Equal(t, Params{XMSSLeaves: "full"}, cfg.params())
}

func TestNew(t *testing.T) {
	log, _ := logrustest.NewNullLogger()
	out := filepath.Join(t.TempDir(), "out")

	if !xmss.Supported {
		gen, err := New(log, validConfig(out))
		require.ErrorIs(t, err, xmss.ErrUnsupported)
		assert.Nil(t, gen)
		assert.NoDirExists(t, out)

		return
	}

	for _, tt := range invalidConfigs {
		t.Run(tt.name, func(t *testing.T) {
			cfg := validConfig(out)
			tt.change(&cfg)

			gen, err := New(log, cfg)
			require.EqualError(t, err, tt.want)
			assert.Nil(t, gen)
		})
	}

	gen, err := New(log, validConfig(out))
	require.NoError(t, err)
	assert.NotNil(t, gen)

	// New only validates: the files are made by Run.
	assert.NoDirExists(t, out)
}

// TestGenerateKeys generates the keys of validators with every output there is, then
// resumes the run with one more account, refuses to resume it over other ranges, and
// generates the key of a builder.
func TestGenerateKeys(t *testing.T) {
	requireXMSS(t)

	ctx := context.Background()
	seed := testSeed()
	out := filepath.Join(t.TempDir(), "out") // Run creates it
	cfg := validConfig(out)
	log, hook := logrustest.NewNullLogger()

	gen, err := New(log, cfg)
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
		assert.JSONEq(t, `{"xmss_leaves":"0:15","vrf_slots":"0:15"}`, string(readFile(t, base+".json")))
	})

	t.Run("key file", func(t *testing.T) {
		require.Len(t, keys, 2*KeyRecordSize)
		assert.Equal(t, testPubkey, hex.EncodeToString(keys[:36]))
		assert.NotEqual(t, make([]byte, 36), keys[72:108])
		assert.NotEqual(t, keys[:36], keys[72:108])
	})

	t.Run("VRF states", func(t *testing.T) {
		require.Len(t, states, 2*testStateSize)

		root, cache, err := leanvrf.RootAndCache(mustHex32(t, testVRFSeed), testSlots)
		require.NoError(t, err)

		assert.Equal(t, root[:], keys[36:72])
		assert.Equal(t, append(root[:], cache...), states[:testStateSize])
		require.NoError(t, leanvrf.VerifyCache(
			mustHex32(t, testVRFSeed), root, states[leanvrf.RootSize:testStateSize]))

		assert.Equal(t, keys[108:144], states[testStateSize:testStateSize+36])
		assert.NotEqual(t, make([]byte, 36), keys[108:144])
		assert.NotEqual(t, keys[36:72], keys[108:144])
	})

	t.Run("tree caches", func(t *testing.T) {
		require.Len(t, caches, 2*testCacheSize)
		require.NoError(t, xmss.VerifyCache(
			mustHex32(t, testXMSSSeed), mustPubkey(t, testPubkey), caches[:testCacheSize]))
	})

	t.Run("keystore", func(t *testing.T) {
		accountSeed, err := erc8519.Decrypt(keystoreJSON, password, testLeaves)
		require.NoError(t, err)
		assert.Equal(t, testAccountSeed, hex.EncodeToString(accountSeed[:]))

		_, err = erc8519.Decrypt(keystoreJSON, password, xmss.Range{First: 0, Last: 31})
		require.EqualError(t, err, "the public key of the decrypted seed is not the keystore's",
			"a key over other leaves is another key")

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

		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keys[72:108]),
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

		// The VRF keys are built after the leanXMSS keys.
		assert.Equal(t, []string{"leanXMSS public key 2/2", "VRF key 2/2"}, messages(hook, ""))
	})

	t.Run("second run", func(t *testing.T) {
		// A state that differs from what the key hashes to shows that the state of
		// a finished account is kept, not built again.
		marked := append([]byte(nil), states...)
		marked[testStateSize] ^= 0xff
		require.NoError(t, os.WriteFile(base+".vrf", marked, 0o644))

		hook.Reset()

		more := cfg
		more.AccountMax = 3

		gen, err := New(log, more)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)
		require.Equal(t, base+".bin", res.KeyFile)

		keysAfter := readFile(t, base+".bin")
		statesAfter := readFile(t, base+".vrf")

		require.Len(t, keysAfter, 3*KeyRecordSize)
		assert.Equal(t, marked[testStateSize:testStateSize+36], keysAfter[108:144])
		assert.Equal(t, keys[:108], keysAfter[:108])

		require.Len(t, statesAfter, 3*testStateSize)
		assert.Equal(t, marked, statesAfter[:2*testStateSize])
		assert.Equal(t, keysAfter[180:216], statesAfter[2*testStateSize:2*testStateSize+36])
		assert.NotEqual(t, make([]byte, 72), keysAfter[144:216])

		// The keystores and the passwords of the first run are kept.
		assert.Equal(t, keystoreJSON, readFile(t, keystorePath))
		assert.Equal(t, password, readFile(t, secretPath))
		assert.FileExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(keysAfter[144:180]),
			"voting-keystore.json"))

		cachesAfter := readFile(t, base+".xmss")
		require.Len(t, cachesAfter, 3*testCacheSize)
		assert.Equal(t, caches, cachesAfter[:2*testCacheSize])

		assert.Equal(t, []string{"leanXMSS public key 3/3", "VRF key 3/3"}, messages(hook, ""))
	})

	t.Run("other ranges", func(t *testing.T) {
		before := readFile(t, base+".bin")

		for _, change := range []func(cfg *Config){
			func(cfg *Config) { cfg.Leaves = xmss.Range{First: 0, Last: 31} },
			func(cfg *Config) { cfg.VRFSlots = xmss.Range{First: 0, Last: 31} },
			func(cfg *Config) { cfg.VRF = false },
		} {
			other := cfg
			change(&other)

			gen, err := New(log, other)
			require.NoError(t, err)

			res, err := gen.Run(ctx)
			require.ErrorContains(t, err, "keys over other ranges are other keys")
			require.ErrorContains(t, err, base+".json")
			assert.Nil(t, res)
		}

		assert.Equal(t, before, readFile(t, base+".bin"))

		require.NoError(t, os.WriteFile(base+".json", []byte("{"), 0o644))

		gen, err := New(log, cfg)
		require.NoError(t, err)

		_, err = gen.Run(ctx)
		require.ErrorContains(t, err, "failed to decode "+base+".json")
	})

	t.Run("builders", func(t *testing.T) {
		hook.Reset()

		builders := Config{
			Seed: seed, ChainID: 1, Role: erc8517.RoleBuilder, AccountMin: 0, AccountMax: 1,
			OutDir: out, Leaves: testLeaves, VRF: true, Keystores: false, MaxParallel: 1,
		}

		gen, err := New(log, builders)
		require.NoError(t, err)

		res, err := gen.Run(ctx)
		require.NoError(t, err)

		builderBase := filepath.Join(out, testFingerprint+"-1-builder")
		require.Equal(t, builderBase+".bin", res.KeyFile)

		assert.NoFileExists(t, builderBase+".vrf")
		assert.NoFileExists(t, builderBase+".xmss")
		assert.JSONEq(t, `{"xmss_leaves":"0:15"}`, string(readFile(t, builderBase+".json")))

		builderKeys := readFile(t, builderBase+".bin")
		require.Len(t, builderKeys, KeyRecordSize)
		assert.Equal(t, make([]byte, 36), builderKeys[36:])
		assert.NotEqual(t, make([]byte, 36), builderKeys[:36])
		assert.NotEqual(t, keys[:36], builderKeys[:36])

		assert.NoDirExists(t, filepath.Join(out, "keys", "0x"+hex.EncodeToString(builderKeys[:36])))
		assert.Equal(t, []string{"leanXMSS public key 1/1"}, messages(hook, ""))
	})
}

// TestGenerateKeysCancelled stops a run before it starts: nothing is built.
func TestGenerateKeysCancelled(t *testing.T) {
	requireXMSS(t)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	log, hook := logrustest.NewNullLogger()
	out := t.TempDir()

	gen, err := New(log, validConfig(out))
	require.NoError(t, err)

	res, err := gen.Run(ctx)
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, res)
	assert.Empty(t, hook.AllEntries())
	assert.Empty(t, readFile(t, filepath.Join(out, testFingerprint+"-1-validator.bin")))
}
