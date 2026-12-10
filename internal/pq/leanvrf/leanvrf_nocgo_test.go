//go:build !cgo

package leanvrf

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

func TestUnsupported(t *testing.T) {
	require.False(t, Supported)

	slots := xmss.Range{First: 0, Last: 15}

	root, cache, err := RootAndCache([32]byte{1}, slots)
	require.ErrorIs(t, err, xmss.ErrUnsupported)
	assert.Zero(t, root)
	assert.Nil(t, cache)

	size, err := CacheSize(slots)
	require.ErrorIs(t, err, xmss.ErrUnsupported)
	assert.Zero(t, size)

	require.ErrorIs(t, VerifyCache([32]byte{1}, [RootSize]byte{}, nil), xmss.ErrUnsupported)
}
