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
			name: "mainnet validator 0", seed: fromMnemonic,
			chainID: 1, role: RoleValidator, account: 0,
			path:        "m/5326/3600/1/0/0",
			accountSeed: "78897286a417216b2c8fed7023496767bff03e25ce194c3c8123ab1a93feaed1",
			xmssSeed:    "aa81fb7ad2abaadad451a643181480e0c96b3edbfd71a09aea5fe5032072227e",
			vrfSeed:     "e5048c4e07939596458c5b78ce63143c8ba44d228254ab5d8e8325349d740b42",
		},
		{
			name: "mainnet validator 1", seed: fromMnemonic,
			chainID: 1, role: RoleValidator, account: 1,
			path:        "m/5326/3600/1/0/1",
			accountSeed: "6f2f82f43e691d722ec3b2c3c6acd4e27e171089c32147e5b9287d18be9c34c1",
			xmssSeed:    "635f163bd9e56ed4bfd6728a222848d9b165dc239f14addaa92f0831549555bb",
			vrfSeed:     "8d3511f06d95a8e1a6ec04693bb5ad23c6315981472872529f70ef95795f528b",
		},
		{
			name: "mainnet builder 0", seed: fromMnemonic,
			chainID: 1, role: RoleBuilder, account: 0,
			path:        "m/5326/3600/1/1/0",
			accountSeed: "c7e588290de2bacb01c12a2fdab2e5cb7d92d3eaa0ca7dd4964cc5dadc0004c6",
			xmssSeed:    "00d635c0a0c0ff0790158dde24c629ccfdf0e91ee5d3d871fc902a470b68c203",
		},
		{
			name: "hoodi validator 0", seed: fromMnemonic,
			chainID: 560048, role: RoleValidator, account: 0,
			path:        "m/5326/3600/560048/0/0",
			accountSeed: "0c605f1757ec93579bd21b36fc405485831805b12c83f7192a6d8e2e2288f029",
			xmssSeed:    "0e3230b57757ab5f11b934431ddf1e487ef36d66bbd334b00aec0e70f95345ea",
			vrfSeed:     "170aed89e7a5927d5d51f4879f26c35f20fc09fdc4d921bae4e9decd336b8e53",
		},
		{
			name: "largest chain ID and account", seed: rawSeed,
			chainID: 2147483647, role: RoleValidator, account: 2147483647,
			path:        "m/5326/3600/2147483647/0/2147483647",
			accountSeed: "467efb6bfc0ee03abf8895395464b3b44600de04dd19d1454ca105ddccc3d0c6",
			xmssSeed:    "3379ba16de185155bdb07f291453a6bd7892c2ec2bd18ee4133d849a38b29ca6",
			vrfSeed:     "44c79c2244df1d8e6b4b30393e223681ed1e6f60c8d74640a63dcd7841b49ca6",
		},
	}
}

func TestSeedVectors(t *testing.T) {
	for _, c := range seedVectors(t) {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.path, AccountPath(c.chainID, c.role, c.account))

			accountSeed, err := AccountSeed(c.seed, c.chainID, c.role, c.account)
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
			seeds, err := Derive(c.seed, c.chainID, c.role, c.account)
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
			errText: `failed to derive account seed for path "m/5326/3600/1/0/0": ` +
				"seed must be 16 to 64 bytes, got 15",
		},
		{
			name: "chain ID 0", seed: seed, chainID: 0, role: RoleBuilder, account: 7,
			errText: `failed to derive account seed for path "m/5326/3600/0/1/7": ` +
				"chain ID 0 out of range [1, 2147483648)",
		},
		{
			name: "unknown role", seed: seed, chainID: 1, role: Role(2),
			errText: `failed to derive account seed for path "m/5326/3600/1/2/0": ` +
				"unsupported role 2",
		},
		{
			name: "account 2**31", seed: seed, chainID: 1, role: RoleValidator,
			account: hardenedOffset,
			errText: `failed to derive account seed for path "m/5326/3600/1/0/2147483648": ` +
				"index 2147483648 out of range [0, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			seeds, err := Derive(c.seed, c.chainID, c.role, c.account)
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
			accountSeed, err := AccountSeed(c.seed, c.chainID, c.role, c.account)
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
	accountSeed, err := AccountSeed(mustHex(t, testRawSeed), 1, RoleValidator, 0)
	require.NoError(t, err)

	xmssSeed, err := XMSSSeed(accountSeed)
	require.NoError(t, err)

	vrfSeed, err := VRFSeed(accountSeed)
	require.NoError(t, err)

	assert.NotEqual(t, accountSeed, xmssSeed)
	assert.NotEqual(t, accountSeed, vrfSeed)
	assert.NotEqual(t, xmssSeed, vrfSeed)
}
