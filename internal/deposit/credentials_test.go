package deposit

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testAddress is the withdrawal address of the golden cases.
const testAddress = "742d35cc6634c0532925a3b8d73e684b8f8832b2"

func mustAddress(t *testing.T, bareHex string) bellatrix.ExecutionAddress {
	t.Helper()

	raw, err := hex.DecodeString(bareHex)
	require.NoError(t, err)
	require.Len(t, raw, 20)

	return bellatrix.ExecutionAddress(raw)
}

func TestParseCredentialType(t *testing.T) {
	tests := []struct {
		input   string
		want    CredentialType
		wantErr string
	}{
		{input: "0x00", want: CredentialBLS},
		{input: "0x01", want: CredentialExecution},
		{input: "0x02", want: CredentialCompounding},
		{input: "0xb0", want: CredentialBuilder},
		{
			input:   "0x05",
			wantErr: "invalid withdrawal credential type: 0x05 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			// The old tool compared the flag value literally: uppercase is not accepted.
			input:   "0xB0",
			wantErr: "invalid withdrawal credential type: 0xB0 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			input:   "00",
			wantErr: "invalid withdrawal credential type: 00 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			input:   " 0x01",
			wantErr: "invalid withdrawal credential type:  0x01 (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
		{
			input:   "",
			wantErr: "invalid withdrawal credential type:  (must be 0x00, 0x01, 0x02, or 0xb0)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got, err := ParseCredentialType(tt.input)
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
			assert.Equal(t, tt.input, got.String(), "String must round-trip the parsed form")
		})
	}
}

func TestCredentialTypeNeedsAddress(t *testing.T) {
	tests := []struct {
		name string
		typ  CredentialType
		want bool
	}{
		{name: "bls", typ: CredentialBLS, want: false},
		{name: "execution", typ: CredentialExecution, want: true},
		{name: "compounding", typ: CredentialCompounding, want: true},
		{name: "builder", typ: CredentialBuilder, want: true},
		{name: "unknown", typ: CredentialType(0x05), want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.typ.NeedsAddress())
		})
	}
}

func TestBLSCredentials(t *testing.T) {
	tests := []struct {
		name   string
		pubkey string
		// want is empty where no value from the old tool is known; the sha256 relation
		// is checked in every case.
		want string
	}{
		{
			// Withdrawal key of account 0 of the golden mnemonic and the credentials
			// the old tool printed for it (deposit_data_0x00.stdout, line 1).
			name: "golden account 0",
			pubkey: "8ebe599559cbf3abbc6a72b25d8bc13fd9b5075283fcd9ec47b2a0bf6c5148a2" +
				"e9e615b181e5b2c03abe63818ef70c61",
			want: "00eca1f12f398e3ceef109f5f76d8e99f9105e800a90390f1a18895919fd4b3b",
		},
		{
			name: "golden account 1",
			pubkey: "8b52e53cb73723a8f60fe279edfb277f48ec3ae54070326113c7277decd0f1dd" +
				"9fab5267dfe40604c2614028be7860b1",
		},
		{
			name: "zero pubkey",
			pubkey: "0000000000000000000000000000000000000000000000000000000000000000" +
				"00000000000000000000000000000000",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw, err := hex.DecodeString(tt.pubkey)
			require.NoError(t, err)
			require.Len(t, raw, 48)

			got := BLSCredentials(phase0.BLSPubKey(raw))

			hash := sha256.Sum256(raw)
			assert.Equal(t, byte(0x00), got[0])
			assert.Equal(t, hash[1:], got[1:])

			if tt.want != "" {
				assert.Equal(t, tt.want, hex.EncodeToString(got[:]))
			}
		})
	}
}

func TestAddressCredentials(t *testing.T) {
	tests := []struct {
		name    string
		typ     CredentialType
		address string
		want    string
		wantErr string
	}{
		{
			name:    "execution",
			typ:     CredentialExecution,
			address: testAddress,
			want:    "010000000000000000000000" + testAddress,
		},
		{
			name:    "compounding",
			typ:     CredentialCompounding,
			address: testAddress,
			want:    "020000000000000000000000" + testAddress,
		},
		{
			name:    "builder",
			typ:     CredentialBuilder,
			address: testAddress,
			want:    "b00000000000000000000000" + testAddress,
		},
		{
			name:    "zero address",
			typ:     CredentialExecution,
			address: "0000000000000000000000000000000000000000",
			want:    "0100000000000000000000000000000000000000000000000000000000000000",
		},
		{
			name:    "bls takes no address",
			typ:     CredentialBLS,
			address: testAddress,
			wantErr: "withdrawal credential type 0x00 is not built from an execution address",
		},
		{
			name:    "unknown type",
			typ:     CredentialType(0x05),
			address: testAddress,
			wantErr: "withdrawal credential type 0x05 is not built from an execution address",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := AddressCredentials(tt.typ, mustAddress(t, tt.address))
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)
				assert.Equal(t, [32]byte{}, got)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tt.want, hex.EncodeToString(got[:]))
		})
	}
}
