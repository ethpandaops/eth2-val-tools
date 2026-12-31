package pq_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

func TestParseRange(t *testing.T) {
	tests := []struct {
		in      string
		want    pq.Range
		text    string
		wantErr string
	}{
		{in: "0:0", want: pq.Range{}, text: "0:0"},
		{in: "0:65535", want: pq.Range{Last: 65535}, text: "0:65535"},
		{in: " 10 : 20 ", want: pq.Range{First: 10, Last: 20}, text: "10:20"},
		{in: "4294967295:4294967295", want: pq.Range{First: math.MaxUint32, Last: math.MaxUint32},
			text: "4294967295:4294967295"},
		{in: "full", want: pq.FullRange, text: "full"},
		{in: " FULL ", want: pq.FullRange, text: "full"},
		{in: "0:4294967295", want: pq.FullRange, text: "full"},
		{in: "", wantErr: `bad range "": want first:last or full`},
		{in: "5", wantErr: `bad range "5": want first:last or full`},
		{in: "a:5", wantErr: `bad range "a:5": the first index is not a number below 2^32`},
		{in: "-1:5", wantErr: `bad range "-1:5": the first index is not a number below 2^32`},
		{in: "0:4294967296", wantErr: `bad range "0:4294967296": the last index is not a number below 2^32`},
		{in: "0:1:2", wantErr: `bad range "0:1:2": the last index is not a number below 2^32`},
		{in: "6:5", wantErr: "bad range 6:5: the last index is before the first"},
	}

	for _, tt := range tests {
		t.Run(tt.in, func(t *testing.T) {
			got, err := pq.ParseRange(tt.in)
			if tt.wantErr != "" {
				require.EqualError(t, err, tt.wantErr)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
			assert.Equal(t, tt.text, got.String())

			again, err := pq.ParseRange(got.String())
			require.NoError(t, err)
			assert.Equal(t, got, again)
		})
	}
}

func TestRange(t *testing.T) {
	r := pq.Range{First: 10, Last: 20}

	require.NoError(t, r.Validate())
	assert.False(t, r.Full())
	assert.Equal(t, uint64(11), r.Size())
	assert.True(t, r.Contains(10))
	assert.True(t, r.Contains(20))
	assert.False(t, r.Contains(9))
	assert.False(t, r.Contains(21))

	assert.True(t, pq.FullRange.Full())
	assert.Equal(t, uint64(1)<<32, pq.FullRange.Size())
	assert.True(t, pq.FullRange.Contains(0))
	assert.True(t, pq.FullRange.Contains(math.MaxUint32))

	require.EqualError(t, pq.Range{First: 2, Last: 1}.Validate(),
		"bad range 2:1: the last index is before the first")
}

func TestRangeFromLogLifetime(t *testing.T) {
	for b := uint8(0); b <= 32; b++ {
		r, err := pq.RangeFromLogLifetime(b)
		require.NoError(t, err)
		assert.Zero(t, r.First)
		assert.Equal(t, uint64(1)<<b, r.Size())
		log, ok := r.LogLifetime()
		assert.True(t, ok)
		assert.Equal(t, b, log)
	}
	_, err := pq.RangeFromLogLifetime(33)
	require.Error(t, err)
}
