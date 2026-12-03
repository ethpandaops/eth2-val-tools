package signing

import (
	"crypto/sha256"
	"encoding/hex"
	"sync"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/capella"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// sequence returns n bytes counting up from start.
func sequence(start byte, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = start + byte(i)
	}

	return out
}

func testDepositMessage() *phase0.DepositMessage {
	msg := &phase0.DepositMessage{
		WithdrawalCredentials: sequence(0x40, 32),
		Amount:                32_000_000_000,
	}
	copy(msg.PublicKey[:], sequence(0x01, 48))

	return msg
}

func TestDomainTypes(t *testing.T) {
	assert.Equal(t, phase0.DomainType{0x03, 0x00, 0x00, 0x00}, DomainDeposit)
	assert.Equal(t, phase0.DomainType{0x0a, 0x00, 0x00, 0x00}, DomainBLSToExecutionChange)
}

func TestHashTreeRoot(t *testing.T) {
	depositMessage := testDepositMessage()

	depositData := &phase0.DepositData{
		PublicKey:             depositMessage.PublicKey,
		WithdrawalCredentials: depositMessage.WithdrawalCredentials,
		Amount:                depositMessage.Amount,
	}
	copy(depositData.Signature[:], sequence(0x80, 96))

	change := &capella.BLSToExecutionChange{ValidatorIndex: 123456}
	copy(change.FromBLSPubkey[:], sequence(0x10, 48))
	copy(change.ToExecutionAddress[:], sequence(0xa0, len(bellatrix.ExecutionAddress{})))

	forkData := &phase0.ForkData{CurrentVersion: phase0.Version{0x10, 0x00, 0x00, 0x38}}
	copy(forkData.GenesisValidatorsRoot[:], sequence(0x20, 32))

	tests := []struct {
		name      string
		container any
		generated func() ([32]byte, error)
	}{
		{"deposit message", depositMessage, depositMessage.HashTreeRoot},
		{"deposit data", depositData, depositData.HashTreeRoot},
		{"bls to execution change", change, change.HashTreeRoot},
		{"fork data", forkData, forkData.HashTreeRoot},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			want, err := tt.generated()
			require.NoError(t, err)

			got, err := HashTreeRoot(tt.container)
			require.NoError(t, err)
			assert.Equal(t, phase0.Root(want), got)
			assert.NotEqual(t, phase0.Root{}, got)
		})
	}
}

func TestHashTreeRootRejectsNonSSZ(t *testing.T) {
	_, err := HashTreeRoot(map[string]int{"a": 1})
	require.Error(t, err)
	assert.ErrorContains(t, err, "failed to compute hash tree root of map[string]int")
}

func TestHashTreeRootConcurrent(t *testing.T) {
	msg := testDepositMessage()

	want, err := msg.HashTreeRoot()
	require.NoError(t, err)

	const workers = 16

	roots := make([]phase0.Root, workers)
	errs := make([]error, workers)

	var wg sync.WaitGroup

	for i := range workers {
		wg.Add(1)

		go func() {
			defer wg.Done()

			roots[i], errs[i] = HashTreeRoot(testDepositMessage())
		}()
	}

	wg.Wait()

	for i := range workers {
		require.NoError(t, errs[i])
		assert.Equal(t, phase0.Root(want), roots[i])
	}
}

func TestComputeDomain(t *testing.T) {
	// sha256(version | 28 zero bytes | genesis validators root) for the given fork data,
	// which is the hash tree root of a two-field container of two 32-byte leaves.
	forkDataRoot := func(version phase0.Version, root phase0.Root) [32]byte {
		var leaves [64]byte

		copy(leaves[:4], version[:])
		copy(leaves[32:], root[:])

		return sha256.Sum256(leaves[:])
	}

	var genesisRoot phase0.Root

	copy(genesisRoot[:], sequence(0x30, 32))

	tests := []struct {
		name        string
		domainType  phase0.DomainType
		version     phase0.Version
		genesisRoot phase0.Root
		wantHex     string
	}{
		{
			name:       "mainnet deposit domain",
			domainType: DomainDeposit,
			wantHex:    "03000000f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a9",
		},
		{
			name:        "deposit domain of another fork version",
			domainType:  DomainDeposit,
			version:     phase0.Version{0x10, 0x00, 0x00, 0x38},
			genesisRoot: phase0.Root{},
		},
		{
			name:        "bls to execution change domain",
			domainType:  DomainBLSToExecutionChange,
			version:     phase0.Version{0x03, 0x00, 0x00, 0x00},
			genesisRoot: genesisRoot,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ComputeDomain(tt.domainType, tt.version, tt.genesisRoot)
			require.NoError(t, err)

			root := forkDataRoot(tt.version, tt.genesisRoot)

			var want phase0.Domain

			copy(want[:4], tt.domainType[:])
			copy(want[4:], root[:28])

			assert.Equal(t, want, got)

			if tt.wantHex != "" {
				assert.Equal(t, tt.wantHex, hex.EncodeToString(got[:]))
			}
		})
	}
}

func TestSigningRoot(t *testing.T) {
	msg := testDepositMessage()

	msgRoot, err := HashTreeRoot(msg)
	require.NoError(t, err)

	depositDomain, err := ComputeDomain(DomainDeposit, phase0.Version{}, phase0.Root{})
	require.NoError(t, err)

	var otherDomain phase0.Domain

	copy(otherDomain[:], sequence(0xc0, 32))

	tests := []struct {
		name       string
		objectRoot phase0.Root
		domain     phase0.Domain
	}{
		{"zero root and domain", phase0.Root{}, phase0.Domain{}},
		{"deposit message with deposit domain", msgRoot, depositDomain},
		{"deposit message with another domain", msgRoot, otherDomain},
	}

	seen := make(map[phase0.Root]struct{}, len(tests))

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := SigningRoot(tt.objectRoot, tt.domain)
			require.NoError(t, err)

			var leaves [64]byte

			copy(leaves[:32], tt.objectRoot[:])
			copy(leaves[32:], tt.domain[:])

			assert.Equal(t, phase0.Root(sha256.Sum256(leaves[:])), got)

			_, duplicate := seen[got]
			assert.False(t, duplicate, "signing roots of different inputs must differ")

			seen[got] = struct{}{}
		})
	}
}
