package cli

import (
	"bytes"
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type outputValue struct {
	Index int    `json:"index"`
	Name  string `json:"name"`
}

func TestLineWriter(t *testing.T) {
	cases := []struct {
		name       string
		asJSONList bool
		total      int
		want       string
	}{
		{name: "lines, none", total: 0, want: ""},
		{name: "lines, one", total: 1, want: `{"index":0,"name":"n0"}` + "\n"},
		{
			name: "lines, three", total: 3,
			want: `{"index":0,"name":"n0"}` + "\n" +
				`{"index":1,"name":"n1"}` + "\n" +
				`{"index":2,"name":"n2"}` + "\n",
		},
		{name: "list, none", asJSONList: true, total: 0, want: "[\n]\n"},
		{
			name: "list, one", asJSONList: true, total: 1,
			want: "[\n" + `{"index":0,"name":"n0"}` + "\n]\n",
		},
		{
			name: "list, three", asJSONList: true, total: 3,
			want: "[\n" +
				`{"index":0,"name":"n0"},` + "\n" +
				`{"index":1,"name":"n1"},` + "\n" +
				`{"index":2,"name":"n2"}` + "\n" +
				"]\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var buf bytes.Buffer

			lw := newLineWriter(&buf, c.asJSONList, uint64(c.total))

			for i := range c.total {
				require.NoError(t, lw.Write(&outputValue{Index: i, Name: fmt.Sprintf("n%d", i)}))
			}

			require.NoError(t, lw.Close())
			assert.Equal(t, c.want, buf.String())
		})
	}
}

// TestLineWriterStreams checks that every value reaches the writer when it is written,
// in one piece, and not only on Close.
func TestLineWriterStreams(t *testing.T) {
	var chunks []string

	w := writerFunc(func(p []byte) (int, error) {
		chunks = append(chunks, string(p))

		return len(p), nil
	})

	lw := newLineWriter(w, true, 2)

	require.NoError(t, lw.Write(1))
	assert.Equal(t, []string{"[\n1,\n"}, chunks)

	require.NoError(t, lw.Write("two"))
	assert.Equal(t, []string{"[\n1,\n", "\"two\"\n"}, chunks)

	require.NoError(t, lw.Close())
	assert.Equal(t, []string{"[\n1,\n", "\"two\"\n", "]\n"}, chunks)
}

func TestLineWriterErrors(t *testing.T) {
	t.Run("more values than announced", func(t *testing.T) {
		var buf bytes.Buffer

		lw := newLineWriter(&buf, false, 1)
		require.NoError(t, lw.Write(1))
		require.EqualError(t, lw.Write(2), "cannot write more than the 1 announced values")
		assert.Equal(t, "1\n", buf.String())
	})

	t.Run("close before the last value", func(t *testing.T) {
		for _, asJSONList := range []bool{false, true} {
			var buf bytes.Buffer

			lw := newLineWriter(&buf, asJSONList, 2)
			require.NoError(t, lw.Write(1))
			require.EqualError(t, lw.Close(), "wrote 1 of 2 values")
		}
	})

	t.Run("value that cannot be encoded", func(t *testing.T) {
		var buf bytes.Buffer

		lw := newLineWriter(&buf, true, 1)
		err := lw.Write(make(chan int))
		require.ErrorContains(t, err, "could not encode output to json: ")
		assert.Empty(t, buf.String())
	})

	t.Run("failing writer", func(t *testing.T) {
		errClosed := errors.New("pipe closed")
		w := writerFunc(func([]byte) (int, error) { return 0, errClosed })

		lw := newLineWriter(w, true, 1)
		require.ErrorIs(t, lw.Write(1), errClosed)

		empty := newLineWriter(w, true, 0)
		err := empty.Close()
		require.ErrorIs(t, err, errClosed)
		require.EqualError(t, err, "failed to write output: pipe closed")
	})
}

// writerFunc is an io.Writer made of a function.
type writerFunc func(p []byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) {
	return f(p)
}
