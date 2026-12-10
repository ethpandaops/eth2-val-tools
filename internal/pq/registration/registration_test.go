package registration

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// popVector is a proof of possession of testdata/leanxmss_pop.json, which is taken from
// the test vectors of the registration contracts (ethereum/sys-asm#60 at a38d73b).
type popVector struct {
	ChainID    string `json:"chainId"`
	BLSPubkey  string `json:"blsPubkey"`
	XMSSPubkey string `json:"xmssPubkey"`
	PQData     string `json:"pqData"`
	Message    string `json:"message"`
	LeafIndex  uint32 `json:"leafIndex"`
	Signature  string `json:"signature"`
}

type popVectors struct {
	ChainID    string      `json:"chainId"`
	PopDomain  string      `json:"popDomain"`
	Proofs     []popVector `json:"proofs"`
	OtherChain popVector   `json:"otherChain"`
}

func loadVectors(t *testing.T) popVectors {
	t.Helper()

	data, err := os.ReadFile("testdata/leanxmss_pop.json")
	require.NoError(t, err)

	var vectors popVectors

	require.NoError(t, json.Unmarshal(data, &vectors))
	require.NotEmpty(t, vectors.Proofs)

	return vectors
}

func unhex(t *testing.T, s string) []byte {
	t.Helper()

	raw, err := hex.DecodeString(strings.TrimPrefix(s, "0x"))
	require.NoError(t, err)

	return raw
}

func chainID(t *testing.T, s string) uint64 {
	t.Helper()

	id, err := strconv.ParseUint(strings.TrimPrefix(s, "0x"), 16, 64)
	require.NoError(t, err)

	return id
}

func TestPopDomain(t *testing.T) {
	vectors := loadVectors(t)
	domain := PopDomain()

	assert.Equal(t, strings.TrimPrefix(vectors.PopDomain, "0x"), hex.EncodeToString(domain[:]))
}

func TestMessageVectors(t *testing.T) {
	vectors := loadVectors(t)

	other := vectors.OtherChain
	cases := make([]popVector, 0, len(vectors.Proofs)+1)

	for _, proof := range vectors.Proofs {
		proof.ChainID = vectors.ChainID
		cases = append(cases, proof)
	}

	cases = append(cases, other)

	for _, tt := range cases {
		t.Run(tt.BLSPubkey[:10]+"_"+tt.ChainID, func(t *testing.T) {
			bls := [BLSPubkeySize]byte(unhex(t, tt.BLSPubkey))
			pubkey := [xmss.PublicKeySize]byte(unhex(t, tt.XMSSPubkey))

			message := Message(chainID(t, tt.ChainID), bls, pubkey)
			assert.Equal(t, strings.TrimPrefix(tt.Message, "0x"), hex.EncodeToString(message[:]))

			if !xmss.Supported {
				return
			}

			signature := [xmss.SignatureSize]byte(unhex(t, tt.Signature))
			require.NoError(t, xmss.Verify(pubkey, message, signature))

			message[0] ^= 1
			require.Error(t, xmss.Verify(pubkey, message, signature))
		})
	}
}

func TestNew(t *testing.T) {
	if !xmss.Supported {
		t.Skip("no leanXMSS support in this build")
	}

	var (
		bls  = [BLSPubkeySize]byte{1, 2, 3}
		seed = [32]byte{4, 5, 6}
	)

	leaves := xmss.Range{First: 0, Last: 15}

	vrfData, err := VRFData([32]byte{7}, xmss.Range{First: 0, Last: 31}, 32)
	require.NoError(t, err)
	require.Len(t, vrfData, 32)

	request, err := New(31337, bls, seed, leaves, vrfData)
	require.NoError(t, err)

	pubkey, err := xmss.PublicKey(seed, leaves)
	require.NoError(t, err)

	assert.Equal(t, bls, request.BLSPubkey)
	assert.Equal(t, append(pubkey[:], vrfData...), request.PQData)
	require.NoError(t, xmss.Verify(pubkey, Message(31337, bls, pubkey), request.Signature))
	require.Error(t, xmss.Verify(pubkey, Message(31338, bls, pubkey), request.Signature),
		"the proof is bound to the chain")

	calldata := request.Calldata()
	require.Len(t, calldata, 2010, "the validator request of EIP-8483")
	assert.Equal(t, bls[:], calldata[:48])
	assert.Equal(t, request.PQData, calldata[48:116])
	assert.Equal(t, request.Signature[:], calldata[116:])

	builder, err := New(31337, bls, seed, leaves, nil)
	require.NoError(t, err)
	require.Len(t, builder.Calldata(), 1978, "the builder request of EIP-8483")
	assert.Equal(t, pubkey[:], builder.PQData)

	again, err := New(31337, bls, seed, leaves, vrfData)
	require.NoError(t, err)
	assert.Equal(t, request, again, "a request is deterministic")
}

func TestNewRejects(t *testing.T) {
	_, err := New(1, [BLSPubkeySize]byte{}, [32]byte{}, xmss.Range{First: 1, Last: 8}, nil)
	require.ErrorContains(t, err, "leaf 0")
}

func TestVRFData(t *testing.T) {
	if !xmss.Supported {
		t.Skip("no leanXMSS support in this build")
	}

	slots := xmss.Range{First: 0, Last: 31}

	full, err := VRFData([32]byte{7}, slots, 36)
	require.NoError(t, err)
	require.Len(t, full, 36)

	short, err := VRFData([32]byte{7}, slots, 32)
	require.NoError(t, err)
	assert.Equal(t, full[:32], short)

	other, err := VRFData([32]byte{7}, xmss.Range{First: 0, Last: 63}, 36)
	require.NoError(t, err)
	assert.NotEqual(t, full, other, "the root depends on the range")

	for _, size := range []int{0, -1, 37} {
		_, err := VRFData([32]byte{7}, slots, size)
		require.Error(t, err)
	}
}
