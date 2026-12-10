package xmss

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

func TestCacheSize(t *testing.T) {
	tests := []struct {
		leaves pq.Range
		nodes  int
	}{
		{pq.Range{First: 0, Last: 0}, 1},
		{pq.Range{First: 0, Last: 1023}, 1},
		{pq.Range{First: 1023, Last: 1024}, 2},
		{pq.Range{First: 0, Last: 65535}, 64},
		{pq.Range{First: 1000, Last: 65536}, 65},
		{pq.Range{First: math.MaxUint32 - 5000, Last: math.MaxUint32}, 5},
		{pq.FullRange, 1 << 22},
	}

	for _, test := range tests {
		assert.Equal(t, 8+18*test.nodes, CacheSize(test.leaves), "leaves %s", test.leaves)
	}

	// The cache of the full key, the 72 MiB leanVM names.
	assert.Equal(t, 72<<20+8, CacheSize(pq.FullRange))
}
