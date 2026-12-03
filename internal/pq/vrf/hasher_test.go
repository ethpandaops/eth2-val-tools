package vrf_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

func TestCPUHasher(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedB)
	hasher := vrf.NewCPUHasher()

	assert.Equal(t, "cpu", hasher.Name())
	assert.True(t, hasher.UsesCPU())

	for _, depth := range []int{1, 8, 12} {
		state, err := hasher.TreeState(ctx, seed, depth)
		require.NoError(t, err)

		want, err := vrf.ComputeState(ctx, seed, depth)
		require.NoError(t, err)
		assert.Equal(t, want, state, "depth %d", depth)
	}

	_, err := hasher.TreeState(ctx, seed, vrf.TreeDepth+1)
	require.ErrorContains(t, err, "invalid VRF tree depth")

	cancelled, cancel := context.WithCancel(ctx)
	cancel()

	_, err = hasher.TreeState(cancelled, seed, 8)
	require.ErrorIs(t, err, context.Canceled)

	require.NoError(t, hasher.Close())
}
