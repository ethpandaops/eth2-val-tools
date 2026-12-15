package vrf_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

func TestCPUHasher(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedB)
	hasher := vrf.NewCPUHasher()

	assert.Equal(t, "cpu", hasher.Name())
	assert.True(t, hasher.UsesCPU())

	for _, slots := range []pq.Range{{Last: 0}, {First: 100, Last: 4000}, {Last: 1<<18 - 1}} {
		key, err := hasher.Key(ctx, seed, slots)
		require.NoError(t, err)

		want, err := vrf.ComputeKey(ctx, seed, slots)
		require.NoError(t, err)
		assert.Equal(t, want, key, "slots %s", slots)
	}

	_, err := hasher.Key(ctx, seed, pq.Range{First: 1})
	require.ErrorContains(t, err, "the last index is before the first")

	cancelled, cancel := context.WithCancel(ctx)
	cancel()

	_, err = hasher.Key(cancelled, seed, pq.Range{Last: 255})
	require.ErrorIs(t, err, context.Canceled)

	require.NoError(t, hasher.Close())
}
