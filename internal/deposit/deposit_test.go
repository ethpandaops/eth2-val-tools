package deposit

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	blsu "github.com/protolambda/bls12-381-util"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/signing"
)

const (
	// testMnemonic is the public BIP-39 test mnemonic of the golden cases.
	testMnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon about"
	// goldenDir holds the output captured from the old tool (see its cases.json).
	goldenDir = "../cli/testdata/golden"
	// goldenAccounts is the account range [0, goldenAccounts) of the golden cases.
	goldenAccounts = 3
)

// goldenForkVersion is --fork-version 0x10000038 of the golden cases.
var goldenForkVersion = phase0.Version{0x10, 0x00, 0x00, 0x38}

func testSeed(t *testing.T) []byte {
	t.Helper()

	seed, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	return seed
}

func goldenLines(t *testing.T, name string) []string {
	t.Helper()

	raw, err := os.ReadFile(filepath.Join(goldenDir, name))
	require.NoError(t, err)

	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	require.Len(t, lines, goldenAccounts, "golden file %s", name)

	return lines
}

// goldenCredentials builds the credentials of one account the way the deposit-data
// command does: from the withdrawal key for 0x00, from the address otherwise.
func goldenCredentials(t *testing.T, seed []byte, typ CredentialType, account uint64) [32]byte {
	t.Helper()

	if !typ.NeedsAddress() {
		withdrawalKey, err := blskey.DeriveWithdrawal(seed, account)
		require.NoError(t, err)

		return BLSCredentials(phase0.BLSPubKey(withdrawalKey.Pubkey))
	}

	credentials, err := AddressCredentials(typ, mustAddress(t, testAddress))
	require.NoError(t, err)

	return credentials
}

// TestBuildGolden proves that deposit data built on go-eth2-client and dynamic-ssz is
// byte-identical to what the old zrnt-based tool printed. The 0xb0 file is not from the
// old tool, which signed builder deposits under DOMAIN_DEPOSIT: it pins the output under
// DOMAIN_BUILDER_DEPOSIT, whose signatures TestBuildSignature checks.
func TestBuildGolden(t *testing.T) {
	tests := []struct {
		file   string
		typ    string
		amount uint64
	}{
		{file: "deposit_data_0x00.stdout", typ: "0x00", amount: DefaultAmountGwei},
		{file: "deposit_data_0x01.stdout", typ: "0x01", amount: DefaultAmountGwei},
		{file: "deposit_data_0x02.stdout", typ: "0x02", amount: DefaultAmountGwei},
		{file: "deposit_data_0xb0.stdout", typ: "0xb0", amount: DefaultAmountGwei},
		{file: "deposit_data_0x02_amount.stdout", typ: "0x02", amount: 2_048_000_000_000},
	}

	seed := testSeed(t)

	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			typ, err := ParseCredentialType(tt.typ)
			require.NoError(t, err)

			lines := goldenLines(t, tt.file)

			for account := uint64(0); account < goldenAccounts; account++ {
				key, err := blskey.DeriveSigning(seed, account)
				require.NoError(t, err)

				data, err := Build(key, goldenCredentials(t, seed, typ, account),
					tt.amount, goldenForkVersion)
				require.NoError(t, err)

				got, err := json.Marshal(data)
				require.NoError(t, err)
				assert.Equal(t, lines[account], string(got), "account %d", account)
			}
		})
	}
}

func TestBuildFields(t *testing.T) {
	seed := testSeed(t)

	key, err := blskey.DeriveSigning(seed, 7)
	require.NoError(t, err)

	credentials, err := AddressCredentials(CredentialExecution, mustAddress(t, testAddress))
	require.NoError(t, err)

	data, err := Build(key, credentials, 1_000_000_000, goldenForkVersion)
	require.NoError(t, err)

	assert.Equal(t, "m/12381/3600/7/0/0", data.Account)
	assert.Equal(t, hex.EncodeToString(key.Pubkey[:]), data.Pubkey)
	assert.Equal(t, "010000000000000000000000"+testAddress, data.WithdrawalCredentials)
	assert.Equal(t, uint64(1_000_000_000), data.Value)
	assert.Equal(t, 1, data.Version)
	assert.Len(t, data.Signature, 192)
	assert.Len(t, data.DepositDataRoot, 64)

	for name, field := range map[string]string{
		"deposit_data_root":      data.DepositDataRoot,
		"pubkey":                 data.Pubkey,
		"signature":              data.Signature,
		"withdrawal_credentials": data.WithdrawalCredentials,
	} {
		assert.False(t, strings.HasPrefix(field, "0x"), "%s must be bare hex", name)
		assert.Equal(t, strings.ToLower(field), field, "%s must be lowercase", name)
	}
}

// TestDataJSONKeyOrder pins the layout the old tool produced by marshalling a map:
// compact, keys in alphabetical order, the value as a JSON number.
func TestDataJSONKeyOrder(t *testing.T) {
	got, err := json.Marshal(&Data{
		Account:               "m/12381/3600/0/0/0",
		DepositDataRoot:       "aa",
		Pubkey:                "bb",
		Signature:             "cc",
		Value:                 DefaultAmountGwei,
		Version:               1,
		WithdrawalCredentials: "dd",
	})
	require.NoError(t, err)

	assert.Equal(t, `{"account":"m/12381/3600/0/0/0","deposit_data_root":"aa","pubkey":"bb",`+
		`"signature":"cc","value":32000000000,"version":1,"withdrawal_credentials":"dd"}`,
		string(got))
}

// TestBuildSignature checks the signature and the data root against roots computed
// without dynamic-ssz: the generated HashTreeRoot methods of the go-eth2-client types.
func TestBuildSignature(t *testing.T) {
	tests := []struct {
		typ         CredentialType
		amount      uint64
		forkVersion phase0.Version
		domain      phase0.DomainType
		otherDomain phase0.DomainType
	}{
		{
			typ: CredentialBLS, amount: DefaultAmountGwei, forkVersion: goldenForkVersion,
			domain: domainDeposit, otherDomain: domainBuilderDeposit,
		},
		{
			typ: CredentialExecution, amount: DefaultAmountGwei, forkVersion: phase0.Version{},
			domain: domainDeposit, otherDomain: domainBuilderDeposit,
		},
		{
			typ: CredentialCompounding, amount: 2_048_000_000_000, forkVersion: goldenForkVersion,
			domain: domainDeposit, otherDomain: domainBuilderDeposit,
		},
		{
			typ: CredentialBuilder, amount: 1, forkVersion: phase0.Version{0xde, 0xad, 0xbe, 0xef},
			domain: domainBuilderDeposit, otherDomain: domainDeposit,
		},
		{
			typ: CredentialBuilder, amount: DefaultAmountGwei, forkVersion: goldenForkVersion,
			domain: domainBuilderDeposit, otherDomain: domainDeposit,
		},
	}

	seed := testSeed(t)

	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/%d/%x", tt.typ, tt.amount, tt.forkVersion), func(t *testing.T) {
			key, err := blskey.DeriveSigning(seed, 1)
			require.NoError(t, err)

			credentials := goldenCredentials(t, seed, tt.typ, 1)

			data, err := Build(key, credentials, tt.amount, tt.forkVersion)
			require.NoError(t, err)

			sigBytes, err := hex.DecodeString(data.Signature)
			require.NoError(t, err)
			require.Len(t, sigBytes, 96)

			var (
				pubkey blsu.Pubkey
				sig    blsu.Signature
			)

			require.NoError(t, pubkey.Deserialize(&key.Pubkey))
			require.NoError(t, sig.Deserialize((*[96]byte)(sigBytes)))

			message := &phase0.DepositMessage{
				PublicKey:             phase0.BLSPubKey(key.Pubkey),
				WithdrawalCredentials: credentials[:],
				Amount:                phase0.Gwei(tt.amount),
			}

			messageRoot, err := message.HashTreeRoot()
			require.NoError(t, err)

			signingRoot := depositSigningRoot(t, tt.domain, messageRoot, tt.forkVersion)
			assert.True(t, blsu.Verify(&pubkey, signingRoot[:], &sig))

			// The fork version is part of the signed domain.
			otherRoot := depositSigningRoot(t, tt.domain, messageRoot,
				phase0.Version{0xff, 0xff, 0xff, 0xff})
			assert.False(t, blsu.Verify(&pubkey, otherRoot[:], &sig))

			// And so is the domain type: a builder deposit is no validator deposit,
			// and a validator deposit no builder deposit.
			otherRoot = depositSigningRoot(t, tt.otherDomain, messageRoot, tt.forkVersion)
			assert.False(t, blsu.Verify(&pubkey, otherRoot[:], &sig))

			signed := &phase0.DepositData{
				PublicKey:             message.PublicKey,
				WithdrawalCredentials: credentials[:],
				Amount:                message.Amount,
				Signature:             phase0.BLSSignature(sigBytes),
			}

			dataRoot, err := signed.HashTreeRoot()
			require.NoError(t, err)
			assert.Equal(t, hex.EncodeToString(dataRoot[:]), data.DepositDataRoot)
		})
	}
}

// The domain types of the consensus spec, written out here and not taken from the
// signing package: DOMAIN_DEPOSIT and, for builders, DOMAIN_BUILDER_DEPOSIT.
var (
	domainDeposit        = phase0.DomainType{0x03, 0x00, 0x00, 0x00}
	domainBuilderDeposit = phase0.DomainType{0x0e, 0x00, 0x00, 0x00}
)

func TestDomainType(t *testing.T) {
	tests := []struct {
		prefix byte
		want   phase0.DomainType
	}{
		{prefix: 0x00, want: domainDeposit},
		{prefix: 0x01, want: domainDeposit},
		{prefix: 0x02, want: domainDeposit},
		{prefix: 0x0b, want: domainDeposit},
		{prefix: 0xb0, want: domainBuilderDeposit},
	}

	for _, tt := range tests {
		t.Run(fmt.Sprintf("0x%02x", tt.prefix), func(t *testing.T) {
			// Only the prefix counts, not the rest of the credentials.
			credentials := [32]byte{tt.prefix, 0xb0, 31: 0xb0}

			assert.Equal(t, tt.want, DomainType(credentials))
		})
	}
}

func depositSigningRoot(
	t *testing.T, domainType phase0.DomainType, messageRoot [32]byte, forkVersion phase0.Version,
) phase0.Root {
	t.Helper()

	// Deposits are valid across forks of one chain: the genesis validators root of
	// the deposit domain is zero.
	domain, err := signing.ComputeDomain(domainType, forkVersion, phase0.Root{})
	require.NoError(t, err)

	signingRoot, err := signing.SigningRoot(messageRoot, domain)
	require.NoError(t, err)

	return signingRoot
}

func TestBuildDeterministic(t *testing.T) {
	seed := testSeed(t)

	key, err := blskey.DeriveSigning(seed, 0)
	require.NoError(t, err)

	credentials := goldenCredentials(t, seed, CredentialBLS, 0)

	first, err := Build(key, credentials, DefaultAmountGwei, goldenForkVersion)
	require.NoError(t, err)

	second, err := Build(key, credentials, DefaultAmountGwei, goldenForkVersion)
	require.NoError(t, err)
	assert.Equal(t, first, second)

	otherAmount, err := Build(key, credentials, DefaultAmountGwei+1, goldenForkVersion)
	require.NoError(t, err)
	assert.NotEqual(t, first.Signature, otherAmount.Signature)
	assert.NotEqual(t, first.DepositDataRoot, otherAmount.DepositDataRoot)

	otherFork, err := Build(key, credentials, DefaultAmountGwei, phase0.Version{})
	require.NoError(t, err)
	assert.NotEqual(t, first.Signature, otherFork.Signature)
}

func TestBuildNilKey(t *testing.T) {
	data, err := Build(nil, [32]byte{}, DefaultAmountGwei, goldenForkVersion)
	require.EqualError(t, err, "validator signing key is missing")
	assert.Nil(t, data)
}

func TestDefaultAmountGwei(t *testing.T) {
	assert.Equal(t, uint64(32_000_000_000), DefaultAmountGwei)
}
