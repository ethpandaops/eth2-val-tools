package xmss

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParseRange(t *testing.T) {
	tests := []struct {
		in      string
		want    Range
		wantErr string
	}{
		{in: "0:0", want: Range{}},
		{in: "0:65535", want: Range{First: 0, Last: 65535}},
		{in: " 16 : 31 ", want: Range{First: 16, Last: 31}},
		{in: "0:4294967295", want: FullRange},
		{in: "full", want: FullRange},
		{in: "FULL", want: FullRange},
		{in: "", wantErr: "want first:last or full"},
		{in: "12", wantErr: "want first:last or full"},
		{in: "a:3", wantErr: "bad first index"},
		{in: "3:b", wantErr: "bad last index"},
		{in: "-1:3", wantErr: "bad first index"},
		{in: "0:4294967296", wantErr: "bad last index"},
		{in: "4:3", wantErr: "the last index is before the first"},
	}

	for _, test := range tests {
		t.Run(test.in, func(t *testing.T) {
			got, err := ParseRange(test.in)
			if test.wantErr != "" {
				require.ErrorContains(t, err, test.wantErr)

				return
			}

			require.NoError(t, err)
			assert.Equal(t, test.want, got)

			again, err := ParseRange(got.String())
			require.NoError(t, err)
			assert.Equal(t, got, again, "String is what ParseRange reads")
		})
	}
}

func TestRange(t *testing.T) {
	r := Range{First: 4, Last: 9}

	assert.Equal(t, "4:9", r.String())
	assert.False(t, r.Full())
	assert.True(t, r.Contains(4))
	assert.True(t, r.Contains(9))
	assert.False(t, r.Contains(3))
	assert.False(t, r.Contains(10))
	require.NoError(t, r.Validate())

	assert.Equal(t, "full", FullRange.String())
	assert.True(t, FullRange.Full())
	assert.True(t, FullRange.Contains(0))
	assert.True(t, FullRange.Contains(math.MaxUint32))

	require.ErrorContains(t, Range{First: 2, Last: 1}.Validate(),
		"the last index is before the first")
}
