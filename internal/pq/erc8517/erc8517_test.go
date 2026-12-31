package erc8517

import (
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tyler-smith/go-bip39"
)

const (
	testMnemonic   = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
	testPassphrase = "TREZOR"
	testRawSeed    = "3141592653589793238462643383279502884197169399375105820974944592"
	// testMnemonicSeed is the BIP-39 test vector for testMnemonic with testPassphrase.
	testMnemonicSeed = "c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e5349553" +
		"1f09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04"
)

func mustHex(t *testing.T, s string) []byte {
	t.Helper()

	b, err := hex.DecodeString(s)
	require.NoError(t, err)

	return b
}

func mnemonicSeed(t *testing.T) []byte {
	t.Helper()

	seed := bip39.NewSeed(testMnemonic, testPassphrase)
	require.Equal(t, mustHex(t, testMnemonicSeed), seed)

	return seed
}

type seedVector struct {
	generation  uint64
	name        string
	seed        []byte
	chainID     uint64
	role        Role
	account     uint64
	path        string
	accountSeed string
	xmssSeed    string
	vrfSeed     string // empty for builders
}

func seedVectors(t *testing.T) []seedVector {
	t.Helper()

	fromMnemonic := mnemonicSeed(t)
	rawSeed := mustHex(t, testRawSeed)

	return []seedVector{
		{
			name:        "ERC-8517 case 0",
			seed:        fromMnemonic,
			chainID:     1,
			role:        RoleValidator,
			account:     0,
			generation:  0,
			path:        "m/5326/3600/1/0/0/0",
			accountSeed: "ee1d40066f53bd0d20a88ab57c1280de92664310e9d761cbbdaeca74a4f423ee",
			xmssSeed:    "ba3b36677abd2e43ea745ce0e5edb213f30ed7d9e57d12af13108bfca66f4143",
			vrfSeed:     "e1519a65ee50baa9d450c011348cc35676a172de941b5f38b627e104001ede12",
		},
		{
			name:        "ERC-8517 case 1",
			seed:        fromMnemonic,
			chainID:     1,
			role:        RoleValidator,
			account:     1,
			generation:  0,
			path:        "m/5326/3600/1/0/1/0",
			accountSeed: "608358cb660b25413ae950b20d1b48a247e48b4639cb367d9d7e0864949217ac",
			xmssSeed:    "c8d90e161986b65ba4006bde8028cdb6d6e4a48fa7d5deaea918a41024d93da4",
			vrfSeed:     "0456e2076e24bd7881540204d23594b8531e75fdbcd63e03013b56b90efc3149",
		},
		{
			name:        "ERC-8517 case 2",
			seed:        fromMnemonic,
			chainID:     1,
			role:        RoleBuilder,
			account:     0,
			generation:  0,
			path:        "m/5326/3600/1/1/0/0",
			accountSeed: "470b58a1f4c83393bb23a1624580572e97498ee71db90638020242ba5e32dfb8",
			xmssSeed:    "52789e0af71ff8a311bb238c676102c07041405c3459462593751183b1914791",
			vrfSeed:     "",
		},
		{
			name:        "ERC-8517 case 3",
			seed:        fromMnemonic,
			chainID:     560048,
			role:        RoleValidator,
			account:     0,
			generation:  0,
			path:        "m/5326/3600/560048/0/0/0",
			accountSeed: "18a45e80de0890e3fd960d7c292d99d1f1e47c2f718ca3519a3882765a58374e",
			xmssSeed:    "77b9c9d51131b2838a1925b1a96b13a8d4365ab2d7422d2ce09cad8b0164101a",
			vrfSeed:     "895afc24e4eb57281c848149244f667446b10ad73f327e0eb5e60471563b4fed",
		},
		{
			name:        "ERC-8517 case 4",
			seed:        rawSeed,
			chainID:     2147483647,
			role:        RoleValidator,
			account:     2147483647,
			generation:  2147483647,
			path:        "m/5326/3600/2147483647/0/2147483647/2147483647",
			accountSeed: "ee80d82949019113c4bac1dc6179d02ab0dcf2c2a57cf22a7e34af531d97097e",
			xmssSeed:    "a25e5720b4f13345f1dff03ef8ecb7498fe88160f0789260a253b24464345d24",
			vrfSeed:     "835f93ded2fcbf3503f479e018dcaa9a0746e637696a2c2b9530131665701239",
		},
		{
			name:        "ERC-8517 case 5",
			seed:        fromMnemonic,
			chainID:     1,
			role:        RoleValidator,
			account:     0,
			generation:  1,
			path:        "m/5326/3600/1/0/0/1",
			accountSeed: "43068227ffb4a0eccf2aa741137bcfce1def34d269be0061751daabdf7e4572e",
			xmssSeed:    "8d256532b45f1ce581becdb15f4f91c2044bc79d2414d8a0326bdc337c4c51cc",
			vrfSeed:     "b233521492f5a56d01591f0b6ed089747049dd5eee459c581a55858051ee273d",
		},
	}
}

func TestSeedVectors(t *testing.T) {
	for _, c := range seedVectors(t) {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.path, AccountPath(c.chainID, c.role, c.account, c.generation))

			accountSeed, err := AccountSeed(c.seed, c.chainID, c.role, c.account, c.generation)
			require.NoError(t, err)
			assert.Equal(t, c.accountSeed, hex.EncodeToString(accountSeed[:]))

			xmssSeed, err := XMSSSeed(accountSeed)
			require.NoError(t, err)
			assert.Equal(t, c.xmssSeed, hex.EncodeToString(xmssSeed[:]))

			if c.vrfSeed == "" {
				return
			}

			vrfSeed, err := VRFSeed(accountSeed)
			require.NoError(t, err)
			assert.Equal(t, c.vrfSeed, hex.EncodeToString(vrfSeed[:]))
		})
	}
}

func TestDerive(t *testing.T) {
	for _, c := range seedVectors(t) {
		t.Run(c.name, func(t *testing.T) {
			seeds, err := Derive(c.seed, c.chainID, c.role, c.account, c.generation)
			require.NoError(t, err)

			assert.Equal(t, c.path, seeds.Path)
			assert.Equal(t, c.accountSeed, hex.EncodeToString(seeds.Account[:]))
			assert.Equal(t, c.xmssSeed, hex.EncodeToString(seeds.XMSS[:]))

			if c.role == RoleBuilder {
				assert.Nil(t, seeds.VRF, "builders have no VRF seed")

				return
			}

			require.NotNil(t, seeds.VRF)
			assert.Equal(t, c.vrfSeed, hex.EncodeToString(seeds.VRF[:]))
		})
	}
}

func TestDeriveRejectsOutOfRange(t *testing.T) {
	seed := make([]byte, 32)

	cases := []struct {
		name    string
		seed    []byte
		chainID uint64
		role    Role
		account uint64
		errText string
	}{
		{
			name: "short seed", seed: make([]byte, 15), chainID: 1, role: RoleValidator,
			errText: `failed to derive account seed for path "m/5326/3600/1/0/0/0": ` +
				"seed must be 16 to 64 bytes, got 15",
		},
		{
			name: "chain ID 0", seed: seed, chainID: 0, role: RoleBuilder, account: 7,
			errText: `failed to derive account seed for path "m/5326/3600/0/1/7/0": ` +
				"chain ID 0 out of range [1, 2147483648)",
		},
		{
			name: "unknown role", seed: seed, chainID: 1, role: Role(2),
			errText: `failed to derive account seed for path "m/5326/3600/1/2/0/0": ` +
				"unsupported role 2",
		},
		{
			name: "account 2**31", seed: seed, chainID: 1, role: RoleValidator,
			account: hardenedOffset,
			errText: `failed to derive account seed for path "m/5326/3600/1/0/2147483648/0": ` +
				"index 2147483648 out of range [0, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			seeds, err := Derive(c.seed, c.chainID, c.role, c.account, 0)
			require.EqualError(t, err, c.errText)
			assert.Equal(t, Seeds{}, seeds)
		})
	}
}

func TestMasterNodeVectors(t *testing.T) {
	cases := []struct {
		name      string
		seed      []byte
		key       string
		chainCode string
	}{
		{
			name:      "mnemonic seed",
			seed:      mnemonicSeed(t),
			key:       "677bd6e9a2326115c3ab6bba3b781135e055220703b4049b3a68f3b44e3bc6ce",
			chainCode: "608452b43eb5cffb4c40cad053235bd7daae1dcab03c53ccdfea69a7e92982ce",
		},
		{
			name:      "raw seed",
			seed:      mustHex(t, testRawSeed),
			key:       "4c6871abf495324e1cc4cf7822d24dcfca7e268cd86fb81c79447a3bfe33d433",
			chainCode: "3f1a9d39e9ecb890cc8f41786055e60eef457d02d00c3f330379057556eb5965",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			n, err := masterNode(c.seed)
			require.NoError(t, err)
			assert.Equal(t, c.key, hex.EncodeToString(n.key[:]))
			assert.Equal(t, c.chainCode, hex.EncodeToString(n.chainCode[:]))
		})
	}
}

func TestMasterNodeSeedLength(t *testing.T) {
	cases := []struct {
		name    string
		seedLen int
		errText string
	}{
		{name: "empty", seedLen: 0, errText: "seed must be 16 to 64 bytes, got 0"},
		{name: "one byte short", seedLen: 15, errText: "seed must be 16 to 64 bytes, got 15"},
		{name: "shortest", seedLen: 16},
		{name: "longest", seedLen: 64},
		{name: "one byte long", seedLen: 65, errText: "seed must be 16 to 64 bytes, got 65"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := masterNode(make([]byte, c.seedLen))
			if c.errText == "" {
				require.NoError(t, err)

				return
			}

			require.EqualError(t, err, c.errText)
		})
	}
}

func TestChild(t *testing.T) {
	parent, err := masterNode(mustHex(t, testRawSeed))
	require.NoError(t, err)

	first, err := parent.child(0)
	require.NoError(t, err)

	last, err := parent.child(hardenedOffset - 1)
	require.NoError(t, err)

	assert.NotEqual(t, parent, first)
	assert.NotEqual(t, first, last)

	again, err := parent.child(0)
	require.NoError(t, err)
	assert.Equal(t, first, again, "derivation is deterministic")

	_, err = parent.child(hardenedOffset)
	require.EqualError(t, err, "index 2147483648 out of range [0, 2147483648)")
}

func TestRejectsOutOfRange(t *testing.T) {
	seed := make([]byte, 32)

	cases := []struct {
		name    string
		seed    []byte
		chainID uint64
		role    Role
		account uint64
		errText string
	}{
		{
			name: "short seed", seed: make([]byte, 15), chainID: 1, role: RoleValidator,
			errText: "seed must be 16 to 64 bytes, got 15",
		},
		{
			name: "long seed", seed: make([]byte, 65), chainID: 1, role: RoleValidator,
			errText: "seed must be 16 to 64 bytes, got 65",
		},
		{
			name: "chain ID 0", seed: seed, chainID: 0, role: RoleValidator,
			errText: "chain ID 0 out of range [1, 2147483648)",
		},
		{
			name: "chain ID 2**31", seed: seed, chainID: hardenedOffset, role: RoleValidator,
			errText: "chain ID 2147483648 out of range [1, 2147483648)",
		},
		{
			name: "unknown role", seed: seed, chainID: 1, role: Role(2),
			errText: "unsupported role 2",
		},
		{
			name: "account 2**31", seed: seed, chainID: 1, role: RoleValidator,
			account: hardenedOffset,
			errText: "index 2147483648 out of range [0, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			accountSeed, err := AccountSeed(c.seed, c.chainID, c.role, c.account, 0)
			require.EqualError(t, err, c.errText)
			assert.Equal(t, [32]byte{}, accountSeed)
		})
	}
}

func TestParseRole(t *testing.T) {
	cases := []struct {
		in      string
		want    Role
		errText string
	}{
		{in: "validator", want: RoleValidator},
		{in: "builder", want: RoleBuilder},
		{in: "", errText: `unknown role "", expected validator or builder`},
		{in: "Validator", errText: `unknown role "Validator", expected validator or builder`},
		{in: "proposer", errText: `unknown role "proposer", expected validator or builder`},
	}
	for _, c := range cases {
		t.Run(c.in, func(t *testing.T) {
			got, err := ParseRole(c.in)
			if c.errText != "" {
				require.EqualError(t, err, c.errText)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, c.want, got)
			assert.Equal(t, c.in, got.String(), "String is the inverse of ParseRole")
		})
	}
}

func TestRoleString(t *testing.T) {
	cases := []struct {
		role Role
		want string
	}{
		{role: RoleValidator, want: "validator"},
		{role: RoleBuilder, want: "builder"},
		{role: Role(2), want: "role(2)"},
	}
	for _, c := range cases {
		t.Run(c.want, func(t *testing.T) {
			assert.Equal(t, c.want, c.role.String())
		})
	}
}

func TestSeedsAreDomainSeparated(t *testing.T) {
	accountSeed, err := AccountSeed(mustHex(t, testRawSeed), 1, RoleValidator, 0, 0)
	require.NoError(t, err)

	xmssSeed, err := XMSSSeed(accountSeed)
	require.NoError(t, err)

	vrfSeed, err := VRFSeed(accountSeed)
	require.NoError(t, err)

	assert.NotEqual(t, accountSeed, xmssSeed)
	assert.NotEqual(t, accountSeed, vrfSeed)
	assert.NotEqual(t, xmssSeed, vrfSeed)
}
