package registration

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// requestVector is testdata/sys_asm_64_<role>_request.json: the request with a real proof
// of possession that the test of the registration contract of the role sends
// (ethereum/sys-asm#64 at 6eedcea1, test/PQRegistration.t.sol). Builders have no VRF data
// and no sweep threshold.
type requestVector struct {
	ChainID        string `json:"chainId"`
	PopDomain      string `json:"popDomain"`
	BLSPubkey      string `json:"blsPubkey"`
	XMSSPubkey     string `json:"xmssPubkey"`
	VRFData        string `json:"vrfData"`
	SweepThreshold uint16 `json:"sweepThreshold"`
	LeafIndex      uint32 `json:"leafIndex"`
	Calldata       string `json:"calldata"`
}

func loadVector(t *testing.T, role erc8517.Role) requestVector {
	t.Helper()

	data, err := os.ReadFile("testdata/sys_asm_64_" + role.String() + "_request.json")
	require.NoError(t, err)

	var vector requestVector

	require.NoError(t, json.Unmarshal(data, &vector))

	return vector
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
	for _, role := range []erc8517.Role{erc8517.RoleValidator, erc8517.RoleBuilder} {
		vector := loadVector(t, role)
		domain := PopDomain(role)

		assert.Equal(t, strings.TrimPrefix(vector.PopDomain, "0x"), hex.EncodeToString(domain[:]))
	}
}

// TestContractVector reads the requests of the contract tests as a Request, and checks
// their proofs of possession with leanVM.
func TestContractVector(t *testing.T) {
	for _, role := range []erc8517.Role{erc8517.RoleValidator, erc8517.RoleBuilder} {
		t.Run(role.String(), func(t *testing.T) { testContractVector(t, role) })
	}
}

func testContractVector(t *testing.T, role erc8517.Role) {
	vector := loadVector(t, role)
	calldata := unhex(t, vector.Calldata)
	bls := [BLSPubkeySize]byte(unhex(t, vector.BLSPubkey))
	pubkey := [xmss.PublicKeySize]byte(unhex(t, vector.XMSSPubkey))
	pqData := append(pubkey[:], unhex(t, vector.VRFData)...)

	proof := calldata[len(calldata)-ProofSize:]

	var signature [xmss.SignatureSize]byte
	copy(signature[:], proof)
	assert.Equal(t, vector.LeafIndex, binary.BigEndian.Uint32(signature[:]))

	request := Request{
		BLSPubkey:      bls,
		PQData:         pqData,
		SweepThreshold: vector.SweepThreshold,
		LeafIndex:      vector.LeafIndex,
		Signature:      signature,
	}
	assert.Equal(t, calldata, request.Calldata())

	if !xmss.Supported {
		return
	}

	id := chainID(t, vector.ChainID)
	message := Message(id, role, bls, pubkey)

	require.NoError(t, xmss.Verify(pubkey, message, signature))
	require.Error(t, xmss.Verify(pubkey, Message(id+1, role, bls, pubkey), signature),
		"the proof is bound to the chain")

	message[0] ^= 1
	require.Error(t, xmss.Verify(pubkey, message, signature))
}

func TestNew(t *testing.T) {
	if !xmss.Supported {
		t.Skip("no leanXMSS support in this build")
	}

	var (
		bls  = [BLSPubkeySize]byte{1, 2, 3}
		seed = [32]byte{4, 5, 6}
	)

	leaves := pq.Range{First: 0x0102, Last: 0x0111}

	key, err := xmss.NewSecretKey(seed, leaves)
	require.NoError(t, err)

	defer key.Close()

	vrfKey, err := vrf.ComputeKey(t.Context(), [32]byte{7}, pq.Range{First: 0, Last: 31})
	require.NoError(t, err)

	vrfData := vrfKey.Root[:]

	request, err := New(31337, bls, key, vrfData, 0x1234)
	require.NoError(t, err)

	pubkey, err := xmss.PublicKey(seed, leaves)
	require.NoError(t, err)

	assert.Equal(t, bls, request.BLSPubkey)
	assert.Equal(t, append(pubkey[:], vrfData...), request.PQData)
	assert.Equal(t, uint16(0x1234), request.SweepThreshold)
	require.NoError(t, xmss.Verify(pubkey,
		Message(31337, erc8517.RoleValidator, bls, pubkey), request.Signature))
	require.Error(t, xmss.Verify(pubkey,
		Message(31338, erc8517.RoleValidator, bls, pubkey), request.Signature),
		"the proof is bound to the chain")
	require.Error(t, xmss.Verify(pubkey,
		Message(31337, erc8517.RoleBuilder, bls, pubkey), request.Signature),
		"the proof is bound to the role")

	assert.Equal(t, leaves.First, request.LeafIndex)
	assert.Equal(t, leaves.First, binary.BigEndian.Uint32(request.Signature[:]))

	calldata := request.Calldata()
	require.Len(t, calldata, 2394, "the validator request of ethereum/sys-asm#64")
	assert.Equal(t, bls[:], calldata[:48])
	assert.Equal(t, request.PQData, calldata[48:128])
	assert.Equal(t, []byte{0x12, 0x34}, calldata[128:130])
	assert.Equal(t, leaves.First, binary.BigEndian.Uint32(calldata[130:]))
	assert.Equal(t, request.Signature[:], calldata[130:])

	builder, err := New(31337, bls, key, nil, 0x1234)
	require.NoError(t, err)
	require.Len(t, builder.Calldata(), 2352, "the builder request of ethereum/sys-asm#64")
	assert.Equal(t, pubkey[:], builder.PQData)
	assert.Zero(t, builder.SweepThreshold)
	require.NoError(t, xmss.Verify(pubkey,
		Message(31337, erc8517.RoleBuilder, bls, pubkey), builder.Signature))

	again, err := New(31337, bls, key, vrfData, 0x1234)
	require.NoError(t, err)
	assert.Equal(t, request, again, "a request is deterministic")

	// A key loaded from its tree cache gives the same request.
	_, cache, err := xmss.PublicKeyAndCache(seed, leaves)
	require.NoError(t, err)

	loaded, err := xmss.LoadSecretKey(seed, pubkey, cache)
	require.NoError(t, err)

	defer loaded.Close()

	fromCache, err := New(31337, bls, loaded, vrfData, 0x1234)
	require.NoError(t, err)
	assert.Equal(t, request, fromCache)

	_, err = New(31337, bls, key, vrfData[:32], 0)
	require.EqualError(t, err, "VRF data of 32 bytes, want 40")
}
