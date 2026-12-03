package blschange

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/capella"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	blsu "github.com/protolambda/bls12-381-util"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/crypto/sha3"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/signing"
)

const (
	// testMnemonic is the public BIP-39 test mnemonic of the golden cases.
	testMnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon about"
	// goldenFile is the output of the old tool for the bls_address_change case of
	// cases.json: accounts 0..2, one message per line, lowercase execution address.
	goldenFile = "../cli/testdata/golden/bls_address_change.stdout"
	// goldenAccounts is the account range [0, goldenAccounts) of the golden case.
	goldenAccounts = 3

	// The old tool printed the execution address in lowercase; go-eth2-client prints
	// it EIP-55 checksummed. That is the one intended output difference (decision D2a).
	//
	// The checksummed form is not the spelling of the --execution-address argument in
	// cases.json (0x742d35Cc6634C0532925a3b8D73e684B8F8832B2): that mixed-case string
	// is not a valid EIP-55 checksum. TestChecksummedAddress derives the form below
	// independently of go-eth2-client.
	lowercaseAddress   = "0x742d35cc6634c0532925a3b8d73e684b8f8832b2"
	checksummedAddress = "0x742d35Cc6634C0532925a3b8d73e684b8f8832b2"

	goldenGenesisValidatorsRoot = "4b363db94e286120d76eb905340fdd4e54bfe9f06bf33ff6cf5ad27f511bfe95"
)

// goldenForkVersion is --fork-version 0x10000038 of the golden case.
var goldenForkVersion = phase0.Version{0x10, 0x00, 0x00, 0x38}

func testSeed(t *testing.T) []byte {
	t.Helper()

	seed, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	return seed
}

func testAddress(t *testing.T) bellatrix.ExecutionAddress {
	t.Helper()

	raw, err := hex.DecodeString(strings.TrimPrefix(lowercaseAddress, "0x"))
	require.NoError(t, err)
	require.Len(t, raw, 20)

	return bellatrix.ExecutionAddress(raw)
}

func testGenesisValidatorsRoot(t *testing.T) phase0.Root {
	t.Helper()

	raw, err := hex.DecodeString(goldenGenesisValidatorsRoot)
	require.NoError(t, err)
	require.Len(t, raw, 32)

	return phase0.Root(raw)
}

// eip55 is the EIP-55 checksum encoding of an address, written from the EIP rather than
// taken from go-eth2-client: hex digit i is uppercased when nibble i of
// keccak256(lowercase hex) is 8 or above.
func eip55(t *testing.T, address bellatrix.ExecutionAddress) string {
	t.Helper()

	digits := hex.EncodeToString(address[:])

	keccak := sha3.NewLegacyKeccak256()
	_, err := keccak.Write([]byte(digits))
	require.NoError(t, err)

	nibbles := hex.EncodeToString(keccak.Sum(nil))

	var out strings.Builder

	out.Grow(2 + len(digits))
	out.WriteString("0x")

	for i, digit := range digits {
		if nibbles[i] >= '8' {
			out.WriteString(strings.ToUpper(string(digit)))
		} else {
			out.WriteRune(digit)
		}
	}

	return out.String()
}

// TestChecksummedAddress pins the expected EIP-55 form of the golden address, and the
// test's own encoder to the test vectors of EIP-55.
func TestChecksummedAddress(t *testing.T) {
	vectors := []string{
		"0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
		"0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359",
		"0xdbF03B407c01E7cD3CBea99509d93f8DDDC8C6FB",
		"0xD1220A0cf47c7B9Be7A2E6BA89F429762e7b9aDb",
		checksummedAddress,
	}

	for _, vector := range vectors {
		t.Run(vector, func(t *testing.T) {
			raw, err := hex.DecodeString(strings.ToLower(strings.TrimPrefix(vector, "0x")))
			require.NoError(t, err)
			require.Len(t, raw, 20)

			address := bellatrix.ExecutionAddress(raw)

			assert.Equal(t, vector, eip55(t, address))
			assert.Equal(t, vector, address.String(), "go-eth2-client encoding")
		})
	}

	assert.Equal(t, lowercaseAddress, strings.ToLower(checksummedAddress))
}

// TestBuildGolden proves that the messages are byte-identical to what the old
// zrnt-based tool printed, except for the letter case of the execution address.
func TestBuildGolden(t *testing.T) {
	raw, err := os.ReadFile(goldenFile)
	require.NoError(t, err)

	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	require.Len(t, lines, goldenAccounts)

	seed := testSeed(t)
	address := testAddress(t)
	genesisValidatorsRoot := testGenesisValidatorsRoot(t)

	for account := uint64(0); account < goldenAccounts; account++ {
		line := lines[account]
		addressField := `"to_execution_address":"` + lowercaseAddress + `"`

		require.Equal(t, 1, strings.Count(line, addressField),
			"golden line %d must hold the lowercase address once", account)
		require.Equal(t, 1, strings.Count(line, lowercaseAddress),
			"golden line %d must hold the address nowhere else", account)

		want := strings.Replace(line, addressField,
			`"to_execution_address":"`+checksummedAddress+`"`, 1)

		key, err := blskey.DeriveWithdrawal(seed, account)
		require.NoError(t, err)

		signed, err := Build(key, account, address, goldenForkVersion, genesisValidatorsRoot)
		require.NoError(t, err)

		got, err := json.Marshal(signed)
		require.NoError(t, err)
		assert.Equal(t, want, string(got), "account %d", account)

		// Only the letter case of the address differs from the old output.
		assert.Equal(t, line, strings.Replace(string(got), checksummedAddress,
			lowercaseAddress, 1), "account %d", account)
	}
}

func TestBuildMessage(t *testing.T) {
	seed := testSeed(t)

	key, err := blskey.DeriveWithdrawal(seed, 5)
	require.NoError(t, err)

	signed, err := Build(key, 123456, testAddress(t), goldenForkVersion,
		testGenesisValidatorsRoot(t))
	require.NoError(t, err)
	require.NotNil(t, signed.Message)

	assert.Equal(t, phase0.ValidatorIndex(123456), signed.Message.ValidatorIndex)
	assert.Equal(t, phase0.BLSPubKey(key.Pubkey), signed.Message.FromBLSPubkey)
	assert.Equal(t, testAddress(t), signed.Message.ToExecutionAddress)

	encoded, err := json.Marshal(signed)
	require.NoError(t, err)

	var decoded struct {
		Message struct {
			ValidatorIndex     string `json:"validator_index"`
			FromBLSPubkey      string `json:"from_bls_pubkey"`
			ToExecutionAddress string `json:"to_execution_address"`
		} `json:"message"`
		Signature string `json:"signature"`
	}

	require.NoError(t, json.Unmarshal(encoded, &decoded))

	assert.Equal(t, "123456", decoded.Message.ValidatorIndex)
	assert.Equal(t, key.PubkeyHex(), decoded.Message.FromBLSPubkey)
	assert.Equal(t, checksummedAddress, decoded.Message.ToExecutionAddress)
	assert.Equal(t, "0x"+hex.EncodeToString(signed.Signature[:]), decoded.Signature)

	// The JSON is the beacon API form: it reads back into the spec type unchanged.
	var roundTrip capella.SignedBLSToExecutionChange

	require.NoError(t, json.Unmarshal(encoded, &roundTrip))
	assert.Equal(t, *signed.Message, *roundTrip.Message)
	assert.Equal(t, signed.Signature, roundTrip.Signature)
}

// TestBuildSignature checks the signature against a message root computed without
// dynamic-ssz: the generated HashTreeRoot method of the go-eth2-client type.
func TestBuildSignature(t *testing.T) {
	tests := []struct {
		name                  string
		account               uint64
		validatorIndex        uint64
		forkVersion           phase0.Version
		genesisValidatorsRoot phase0.Root
	}{
		{
			name:                  "golden input",
			account:               0,
			validatorIndex:        0,
			forkVersion:           goldenForkVersion,
			genesisValidatorsRoot: testGenesisValidatorsRoot(t),
		},
		{
			name:                  "index differs from account",
			account:               2,
			validatorIndex:        987654321,
			forkVersion:           goldenForkVersion,
			genesisValidatorsRoot: testGenesisValidatorsRoot(t),
		},
		{
			name:                  "zero fork version and root",
			account:               1,
			validatorIndex:        1,
			forkVersion:           phase0.Version{},
			genesisValidatorsRoot: phase0.Root{},
		},
	}

	seed := testSeed(t)
	address := testAddress(t)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			key, err := blskey.DeriveWithdrawal(seed, tt.account)
			require.NoError(t, err)

			signed, err := Build(key, tt.validatorIndex, address, tt.forkVersion,
				tt.genesisValidatorsRoot)
			require.NoError(t, err)

			var (
				pubkey blsu.Pubkey
				sig    blsu.Signature
			)

			require.NoError(t, pubkey.Deserialize(&key.Pubkey))
			require.NoError(t, sig.Deserialize((*[96]byte)(&signed.Signature)))

			message := &capella.BLSToExecutionChange{
				ValidatorIndex:     phase0.ValidatorIndex(tt.validatorIndex),
				FromBLSPubkey:      phase0.BLSPubKey(key.Pubkey),
				ToExecutionAddress: address,
			}

			messageRoot, err := message.HashTreeRoot()
			require.NoError(t, err)

			signingRoot := changeSigningRoot(t, messageRoot, tt.forkVersion,
				tt.genesisValidatorsRoot)
			assert.True(t, blsu.Verify(&pubkey, signingRoot[:], &sig))

			// Fork version and genesis validators root are both part of the domain.
			otherFork := changeSigningRoot(t, messageRoot,
				phase0.Version{0xff, 0xff, 0xff, 0xff}, tt.genesisValidatorsRoot)
			assert.False(t, blsu.Verify(&pubkey, otherFork[:], &sig))

			otherGenesis := changeSigningRoot(t, messageRoot, tt.forkVersion,
				phase0.Root{0xff})
			assert.False(t, blsu.Verify(&pubkey, otherGenesis[:], &sig))
		})
	}
}

func changeSigningRoot(
	t *testing.T,
	messageRoot [32]byte,
	forkVersion phase0.Version,
	genesisValidatorsRoot phase0.Root,
) phase0.Root {
	t.Helper()

	domain, err := signing.ComputeDomain(signing.DomainBLSToExecutionChange, forkVersion,
		genesisValidatorsRoot)
	require.NoError(t, err)

	signingRoot, err := signing.SigningRoot(messageRoot, domain)
	require.NoError(t, err)

	return signingRoot
}

func TestBuildNilKey(t *testing.T) {
	signed, err := Build(nil, 0, bellatrix.ExecutionAddress{}, goldenForkVersion, phase0.Root{})
	require.EqualError(t, err, "withdrawal key is missing")
	assert.Nil(t, signed)
}
