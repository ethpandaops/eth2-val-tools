package keygen

import (
	"errors"
	"fmt"
	"io"
	"os"
)

// recordFile is a file of fixed-size records. Record i is at offset i*size, so a file
// that was only written at high indexes is sparse below them. All methods are safe for
// concurrent use: every access is a positioned read or write.
type recordFile struct {
	f    *os.File
	size int
}

// openRecordFile opens the file at path for records of the given size and creates it
// when it does not exist. Existing records are kept.
func openRecordFile(path string, size int) (*recordFile, error) {
	if size <= 0 {
		return nil, fmt.Errorf("invalid record size %d", size)
	}

	//nolint:gosec // G304: the path is the output file the caller asked for.
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}

	return &recordFile{f: f, size: size}, nil
}

// openRecordFileForRead opens the file at path for reading records of the given size.
// The file must exist.
func openRecordFileForRead(path string, size int) (*recordFile, error) {
	if size <= 0 {
		return nil, fmt.Errorf("invalid record size %d", size)
	}

	//nolint:gosec // G304: the path is the file the caller asked for.
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}

	return &recordFile{f: f, size: size}, nil
}

func (r *recordFile) offset(index uint64) int64 {
	return int64(index) * int64(r.size)
}

// Read returns record index. A record that is not or only partly within the file is
// all zero.
func (r *recordFile) Read(index uint64) ([]byte, error) {
	record := make([]byte, r.size)

	n, err := r.f.ReadAt(record, r.offset(index))
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("failed to read record %d: %w", index, err)
	}

	if n != r.size {
		clear(record)
	}

	return record, nil
}

// ReadAt returns the n bytes at the given offset within record index. Bytes that are not
// within the file are zero.
func (r *recordFile) ReadAt(index uint64, offset, n int) ([]byte, error) {
	if offset < 0 || n < 0 || offset > r.size || n > r.size-offset {
		return nil, fmt.Errorf("%d bytes at offset %d are not within a record of %d bytes of %s",
			n, offset, r.size, r.f.Name())
	}

	data := make([]byte, n)

	read, err := r.f.ReadAt(data, r.offset(index)+int64(offset))
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("failed to read record %d: %w", index, err)
	}

	clear(data[read:])

	return data, nil
}

// Write stores record index, which must have the record size of the file.
func (r *recordFile) Write(index uint64, record []byte) error {
	if len(record) != r.size {
		return fmt.Errorf("record of %d bytes for %s, want %d", len(record), r.f.Name(), r.size)
	}

	return r.WriteAt(index, 0, record)
}

// WriteAt stores data at the given offset within record index and leaves the rest of
// the record as it is.
func (r *recordFile) WriteAt(index uint64, offset int, data []byte) error {
	if offset < 0 || offset > r.size || len(data) > r.size-offset {
		return fmt.Errorf("%d bytes at offset %d do not fit a record of %d bytes of %s",
			len(data), offset, r.size, r.f.Name())
	}

	if _, err := r.f.WriteAt(data, r.offset(index)+int64(offset)); err != nil {
		return fmt.Errorf("failed to write record %d: %w", index, err)
	}

	return nil
}

// Grow extends the file with zero bytes so that it holds at least the given number of
// records. It never shortens the file.
func (r *recordFile) Grow(records uint64) error {
	info, err := r.f.Stat()
	if err != nil {
		return err
	}

	size := r.offset(records)
	if info.Size() >= size {
		return nil
	}

	return r.f.Truncate(size)
}

// Sync commits what was written to the file to its storage.
func (r *recordFile) Sync() error {
	return r.f.Sync()
}

// Name is the path the file was opened with.
func (r *recordFile) Name() string {
	return r.f.Name()
}

// Close closes the file.
func (r *recordFile) Close() error {
	return r.f.Close()
}
