package cli

import (
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
)

func TestParseHex(t *testing.T) {
	cases := []struct {
		name  string
		input string
		size  int
		want  []byte
		fails bool
	}{
		{name: "with prefix", input: "0x10000038", size: 4, want: []byte{0x10, 0, 0, 0x38}},
		{name: "without prefix", input: "10000038", size: 4, want: []byte{0x10, 0, 0, 0x38}},
		{name: "upper case", input: "0xABCDEF01", size: 4, want: []byte{0xab, 0xcd, 0xef, 0x01}},
		{name: "mixed case", input: "0xaBcDeF01", size: 4, want: []byte{0xab, 0xcd, 0xef, 0x01}},
		{name: "one byte", input: "0xff", size: 1, want: []byte{0xff}},
		{name: "too short", input: "0x100000", size: 4, fails: true},
		{name: "too long", input: "0x1000003800", size: 4, fails: true},
		{name: "odd digits", input: "0x1000003", size: 4, fails: true},
		{name: "not hex", input: "0x1000003g", size: 4, fails: true},
		{name: "empty", input: "", size: 4, fails: true},
		{name: "prefix only", input: "0x", size: 4, fails: true},
		{name: "upper case prefix", input: "0X10000038", size: 4, fails: true},
		{name: "double prefix", input: "0x0x10000038", size: 4, fails: true},
		{name: "spaces", input: " 0x10000038", size: 4, fails: true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := parseHex(c.input, c.size)
			if c.fails {
				require.EqualError(t, err,
					"expected "+strconv.Itoa(c.size)+" bytes of hex, got "+strconv.Quote(c.input))
				assert.Nil(t, got)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, c.want, got)
		})
	}
}

func TestParseForkVersion(t *testing.T) {
	for _, input := range []string{"0x10000038", "10000038"} {
		version, err := parseForkVersion(input)
		require.NoError(t, err)
		assert.Equal(t, phase0.Version{0x10, 0x00, 0x00, 0x38}, version)
	}

	for _, input := range []string{"", "0x100000", "0x1000003800", "0xzz000038"} {
		version, err := parseForkVersion(input)
		require.EqualError(t, err, "expected 4 bytes of hex, got "+strconv.Quote(input))
		assert.Equal(t, phase0.Version{}, version)
	}
}

func TestParseRoot(t *testing.T) {
	want := phase0.Root{
		0x4b, 0x36, 0x3d, 0xb9, 0x4e, 0x28, 0x61, 0x20, 0xd7, 0x6e, 0xb9, 0x05, 0x34, 0x0f,
		0xdd, 0x4e, 0x54, 0xbf, 0xe9, 0xf0, 0x6b, 0xf3, 0x3f, 0xf6, 0xcf, 0x5a, 0xd2, 0x7f,
		0x51, 0x1b, 0xfe, 0x95,
	}

	for _, input := range []string{testGenesisRoot, strings.TrimPrefix(testGenesisRoot, "0x")} {
		root, err := parseRoot(input)
		require.NoError(t, err)
		assert.Equal(t, want, root)
	}

	for _, input := range []string{"", "0x4b363d", testGenesisRoot + "00", "0x" + strings.Repeat("zz", 32)} {
		root, err := parseRoot(input)
		require.EqualError(t, err, "expected 32 bytes of hex, got "+strconv.Quote(input))
		assert.Equal(t, phase0.Root{}, root)
	}
}

func TestParseAddress(t *testing.T) {
	want := bellatrix.ExecutionAddress{
		0x74, 0x2d, 0x35, 0xcc, 0x66, 0x34, 0xc0, 0x53, 0x29, 0x25,
		0xa3, 0xb8, 0xd7, 0x3e, 0x68, 0x4b, 0x8f, 0x88, 0x32, 0xb2,
	}

	inputs := []string{
		// EIP-55, lower case, upper case, a wrong checksum and no prefix all decode.
		goldenAddressNew,
		goldenAddressOld,
		"0x742D35CC6634C0532925A3B8D73E684B8F8832B2",
		"0x742d35Cc6634C0532925a3b8D73e684B8F8832B2",
		"742d35cc6634c0532925a3b8d73e684b8f8832b2",
	}
	for _, input := range inputs {
		address, err := parseAddress(input)
		require.NoError(t, err, input)
		assert.Equal(t, want, address, input)
		assert.Equal(t, goldenAddressNew, address.String(), input)
	}

	for _, input := range []string{"", "0x742d35", goldenAddressOld + "00", "0xnothex"} {
		address, err := parseAddress(input)
		require.EqualError(t, err, "expected 20 bytes of hex, got "+strconv.Quote(input))
		assert.Equal(t, bellatrix.ExecutionAddress{}, address)
	}
}

func TestAccountRangeRegister(t *testing.T) {
	cases := []struct {
		noun     string
		minUsage string
		maxUsage string
	}{
		{
			noun:     nounValidatorIndex,
			minUsage: "Minimum validator index in HD path range (incl.)",
			maxUsage: "Maximum validator index in HD path range (excl.)",
		},
		{
			noun:     nounAccountIndex,
			minUsage: "Minimum account index in HD path range (incl.)",
			maxUsage: "Maximum account index in HD path range (excl.)",
		},
	}
	for _, c := range cases {
		t.Run(c.noun, func(t *testing.T) {
			var accounts accountRange

			fs := pflag.NewFlagSet("test", pflag.ContinueOnError)
			accounts.register(fs, c.noun)

			minFlag := fs.Lookup("source-min")
			require.NotNil(t, minFlag)
			assert.Equal(t, "0", minFlag.DefValue)
			assert.Equal(t, c.minUsage, minFlag.Usage)

			maxFlag := fs.Lookup("source-max")
			require.NotNil(t, maxFlag)
			assert.Equal(t, "0", maxFlag.DefValue)
			assert.Equal(t, c.maxUsage, maxFlag.Usage)

			require.NoError(t, fs.Parse([]string{"--source-min", "3", "--source-max", "18446744073709551615"}))
			assert.Equal(t, accountRange{min: 3, max: 18446744073709551615}, accounts)
			assert.Equal(t, uint64(18446744073709551612), accounts.count())
		})
	}
}

func TestAccountRangeValidate(t *testing.T) {
	cases := []struct {
		name     string
		accounts accountRange
		count    uint64
		err      string
	}{
		{name: "zero", accounts: accountRange{}, count: 0},
		{name: "empty", accounts: accountRange{min: 5, max: 5}, count: 0},
		{name: "some", accounts: accountRange{min: 5, max: 9}, count: 4},
		{
			name: "reversed", accounts: accountRange{min: 5, max: 4},
			err: "invalid range: source-max 4 is below source-min 5",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := c.accounts.validate()
			if c.err != "" {
				require.EqualError(t, err, c.err)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, c.count, c.accounts.count())
		})
	}
}

func TestMaxParallel(t *testing.T) {
	var maxParallel int

	fs := pflag.NewFlagSet("test", pflag.ContinueOnError)
	registerMaxParallel(fs, &maxParallel)

	flag := fs.Lookup("max-parallel")
	require.NotNil(t, flag)
	assert.Equal(t, strconv.Itoa(runtime.NumCPU()), flag.DefValue)
	assert.Equal(t, "Configure maximum number of worker routines doing parallel work.", flag.Usage)
	assert.Equal(t, runtime.NumCPU(), maxParallel)

	require.NoError(t, validateMaxParallel(1))
	require.NoError(t, validateMaxParallel(runtime.NumCPU()))
	require.EqualError(t, validateMaxParallel(0), "invalid max-parallel 0")
	require.EqualError(t, validateMaxParallel(-3), "invalid max-parallel -3")
}

func TestMnemonicSeed(t *testing.T) {
	want, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	seed, err := mnemonicSeed("bad validator mnemonic", "  "+testMnemonic+"\n", "")
	require.NoError(t, err)
	assert.Equal(t, want, seed)

	withPassphrase, err := mnemonicSeed("bad mnemonic", testMnemonic, "TREZOR")
	require.NoError(t, err)
	assert.NotEqual(t, want, withPassphrase)

	for _, words := range []string{"", "abandon abandon abandon", testMnemonic + " about"} {
		seed, err := mnemonicSeed("bad validator mnemonic", words, "")
		require.EqualError(t, err, "bad validator mnemonic: mnemonic is not valid")
		require.ErrorIs(t, err, mnemonic.ErrInvalid)
		assert.Nil(t, seed)
	}
}
