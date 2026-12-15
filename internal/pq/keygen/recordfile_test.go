package keygen

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func openTestRecordFile(t *testing.T, path string, size int) *recordFile {
	t.Helper()

	file, err := openRecordFile(path, size)
	require.NoError(t, err)

	t.Cleanup(func() { _ = file.Close() })

	return file
}

func TestOpenRecordFile(t *testing.T) {
	dir := t.TempDir()

	t.Run("creates the file with mode 0644", func(t *testing.T) {
		path := filepath.Join(dir, "new.bin")

		file, err := openRecordFile(path, 8)
		require.NoError(t, err)
		require.NoError(t, file.Close())

		probe := filepath.Join(dir, "probe")
		require.NoError(t, os.WriteFile(probe, nil, 0o644))

		info, err := os.Stat(path)
		require.NoError(t, err)

		want, err := os.Stat(probe)
		require.NoError(t, err)

		assert.Zero(t, info.Size())
		assert.Equal(t, want.Mode(), info.Mode())
	})

	t.Run("keeps the records of an existing file", func(t *testing.T) {
		path := filepath.Join(dir, "existing.bin")
		require.NoError(t, os.WriteFile(path, []byte("aaaabbbb"), 0o644))

		file := openTestRecordFile(t, path, 4)

		record, err := file.Read(1)
		require.NoError(t, err)
		assert.Equal(t, []byte("bbbb"), record)
	})

	t.Run("refuses a record size that is not positive", func(t *testing.T) {
		for _, size := range []int{0, -1} {
			_, err := openRecordFile(filepath.Join(dir, "invalid.bin"), size)
			require.EqualError(t, err, fmt.Sprintf("invalid record size %d", size))
		}

		assert.NoFileExists(t, filepath.Join(dir, "invalid.bin"))
	})

	t.Run("fails in a directory that does not exist", func(t *testing.T) {
		_, err := openRecordFile(filepath.Join(dir, "missing", "file.bin"), 4)
		require.ErrorIs(t, err, os.ErrNotExist)
	})
}

func TestRecordFileReadWrite(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.bin")
	file := openTestRecordFile(t, path, 4)

	// A record index is the account index: writing record 2 first leaves a hole.
	require.NoError(t, file.Write(2, []byte("cccc")))

	tests := []struct {
		name  string
		index uint64
		want  []byte
	}{
		{name: "hole below the first record written", index: 0, want: make([]byte, 4)},
		{name: "hole next to the record", index: 1, want: make([]byte, 4)},
		{name: "written record", index: 2, want: []byte("cccc")},
		{name: "first record beyond the end", index: 3, want: make([]byte, 4)},
		{name: "far beyond the end", index: 1 << 31, want: make([]byte, 4)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			record, err := file.Read(tt.index)
			require.NoError(t, err)
			assert.Equal(t, tt.want, record)
		})
	}

	t.Run("file content", func(t *testing.T) {
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, append(make([]byte, 8), "cccc"...), data)
	})

	t.Run("overwrites a record", func(t *testing.T) {
		require.NoError(t, file.Write(2, []byte("dddd")))

		record, err := file.Read(2)
		require.NoError(t, err)
		assert.Equal(t, []byte("dddd"), record)
	})

	t.Run("refuses a record of another size", func(t *testing.T) {
		for _, record := range [][]byte{nil, []byte("abc"), []byte("abcde")} {
			require.ErrorContains(t, file.Write(0, record), "want 4")
		}

		record, err := file.Read(0)
		require.NoError(t, err)
		assert.Equal(t, make([]byte, 4), record)
	})
}

func TestRecordFileReadPartialRecord(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.bin")
	require.NoError(t, os.WriteFile(path, []byte("aaaabb"), 0o644))

	file := openTestRecordFile(t, path, 4)

	record, err := file.Read(0)
	require.NoError(t, err)
	assert.Equal(t, []byte("aaaa"), record)

	// Half a record at the end of the file is no record.
	record, err = file.Read(1)
	require.NoError(t, err)
	assert.Equal(t, make([]byte, 4), record)
}

func TestRecordFileWriteAt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.bin")
	file := openTestRecordFile(t, path, 8)

	require.NoError(t, file.Write(1, []byte("aaaabbbb")))
	require.NoError(t, file.WriteAt(1, 4, []byte("cccc")))
	require.NoError(t, file.WriteAt(1, 0, []byte("dd")))
	require.NoError(t, file.WriteAt(1, 8, nil))

	record, err := file.Read(1)
	require.NoError(t, err)
	assert.Equal(t, []byte("ddaacccc"), record)

	// The first half of a record beyond the end: the record is not complete, so it
	// reads as zero, but the bytes are in the file.
	require.NoError(t, file.WriteAt(3, 0, []byte("eeee")))

	record, err = file.Read(3)
	require.NoError(t, err)
	assert.Equal(t, make([]byte, 8), record)

	require.NoError(t, file.WriteAt(3, 4, []byte("ffff")))

	record, err = file.Read(3)
	require.NoError(t, err)
	assert.Equal(t, []byte("eeeeffff"), record)

	record, err = file.Read(2)
	require.NoError(t, err)
	assert.Equal(t, make([]byte, 8), record)

	tests := []struct {
		name   string
		offset int
		data   []byte
	}{
		{name: "negative offset", offset: -1, data: []byte("x")},
		{name: "offset beyond the record", offset: 9, data: nil},
		{name: "data beyond the record", offset: 5, data: []byte("xxxx")},
		{name: "data longer than a record", offset: 0, data: []byte("xxxxxxxxx")},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.ErrorContains(t, file.WriteAt(1, tt.offset, tt.data), "do not fit a record of 8 bytes")

			record, err := file.Read(1)
			require.NoError(t, err)
			assert.Equal(t, []byte("ddaacccc"), record)

			next, err := file.Read(2)
			require.NoError(t, err)
			assert.Equal(t, make([]byte, 8), next)
		})
	}
}

func TestRecordFileReadAt(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.bin")
	require.NoError(t, os.WriteFile(path, []byte("aaaabbbbcc"), 0o644))

	file := openTestRecordFile(t, path, 4)

	tests := []struct {
		name   string
		index  uint64
		offset int
		n      int
		want   string
	}{
		{name: "a whole record", index: 1, offset: 0, n: 4, want: "bbbb"},
		{name: "the start of a record", index: 0, offset: 0, n: 2, want: "aa"},
		{name: "the end of a record", index: 1, offset: 3, n: 1, want: "b"},
		{name: "nothing", index: 1, offset: 4, n: 0, want: ""},
		{name: "a record the file ends in", index: 2, offset: 0, n: 4, want: "cc\x00\x00"},
		{name: "bytes past the end of the file", index: 2, offset: 2, n: 2, want: "\x00\x00"},
		{name: "a record past the end of the file", index: 9, offset: 1, n: 3, want: "\x00\x00\x00"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			data, err := file.ReadAt(test.index, test.offset, test.n)
			require.NoError(t, err)
			assert.Equal(t, []byte(test.want), append([]byte{}, data...))
		})
	}

	rejects := []struct {
		name   string
		offset int
		n      int
		want   string
	}{
		{"negative offset", -1, 1, "1 bytes at offset -1 are not within a record of 4 bytes of "},
		{"negative length", 0, -1, "-1 bytes at offset 0 are not within a record of 4 bytes of "},
		{"offset past the record", 5, 0, "0 bytes at offset 5 are not within a record of 4 bytes of "},
		{"length past the record", 2, 3, "3 bytes at offset 2 are not within a record of 4 bytes of "},
	}

	for _, test := range rejects {
		t.Run(test.name, func(t *testing.T) {
			data, err := file.ReadAt(0, test.offset, test.n)
			require.EqualError(t, err, test.want+path)
			assert.Nil(t, data)
		})
	}
}

func TestRecordFileGrow(t *testing.T) {
	path := filepath.Join(t.TempDir(), "records.bin")
	file := openTestRecordFile(t, path, 4)

	size := func() int64 {
		info, err := os.Stat(path)
		require.NoError(t, err)

		return info.Size()
	}

	require.NoError(t, file.Grow(0))
	assert.Zero(t, size())

	require.NoError(t, file.Write(0, []byte("aaaa")))
	require.NoError(t, file.Grow(3))
	assert.EqualValues(t, 12, size())

	// Growing never shortens the file and keeps what is in it.
	require.NoError(t, file.Write(4, []byte("eeee")))
	require.NoError(t, file.Grow(3))
	require.NoError(t, file.Grow(5))
	assert.EqualValues(t, 20, size())

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	assert.Equal(t, append(append([]byte("aaaa"), make([]byte, 12)...), "eeee"...), data)
}

func TestRecordFileClose(t *testing.T) {
	file, err := openRecordFile(filepath.Join(t.TempDir(), "records.bin"), 4)
	require.NoError(t, err)
	require.NoError(t, file.Close())

	require.ErrorIs(t, file.Close(), os.ErrClosed)
	require.ErrorIs(t, file.Write(0, []byte("aaaa")), os.ErrClosed)
	require.ErrorIs(t, file.Grow(1), os.ErrClosed)

	_, err = file.Read(0)
	require.ErrorIs(t, err, os.ErrClosed)
}

func TestRecordFileConcurrentUse(t *testing.T) {
	const (
		records = 256
		writers = 8
		size    = 64
	)

	path := filepath.Join(t.TempDir(), "records.bin")
	file := openTestRecordFile(t, path, size)

	// Two halves of every record are written by different goroutines, as the public
	// key and the VRF root of an account are.
	var wg sync.WaitGroup

	for writer := range writers {
		wg.Add(2)

		go func() {
			defer wg.Done()

			for index := uint64(writer); index < records; index += writers {
				assert.NoError(t, file.WriteAt(index, 0, bytes.Repeat([]byte{byte(index)}, size/2)))
			}
		}()

		go func() {
			defer wg.Done()

			for index := uint64(writer); index < records; index += writers {
				assert.NoError(t, file.WriteAt(index, size/2, bytes.Repeat([]byte{^byte(index)}, size/2)))

				_, err := file.Read(index)
				assert.NoError(t, err)
			}
		}()
	}

	wg.Wait()

	for index := range uint64(records) {
		record, err := file.Read(index)
		require.NoError(t, err)

		want := append(bytes.Repeat([]byte{byte(index)}, size/2),
			bytes.Repeat([]byte{^byte(index)}, size/2)...)
		require.Equal(t, want, record, "record %d", index)
	}
}
