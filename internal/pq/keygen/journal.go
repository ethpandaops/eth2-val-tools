package keygen

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// journalRecordSize is the size of a record of a journal: the index of the first node of
// a run and the number of its nodes, 4 little-endian bytes each, then the sha256 of the
// nodes.
const journalRecordSize = 8 + sha256.Size

// journal is the record of the runs of nodes of one leanXMSS key that are stored in its
// tree cache, while the key is hashed. A key of many jobs takes long, so a stopped run
// continues it from the cache. The cache alone does not say which of its nodes are
// whole: a crash can leave a write of nodes torn. A run is therefore only named in the
// journal once its nodes are committed to storage, with their hash, and only the runs
// the journal names, whose nodes still have that hash, are taken from the cache. The
// journal is removed when the key is done.
type journal struct {
	f *os.File
}

// journalPath is the path of the journal of an account next to its tree caches.
func journalPath(caches *recordFile, account uint64) string {
	return fmt.Sprintf("%s.%d.part", caches.Name(), account)
}

// openJournal opens the journal at path and creates it when it is not there.
func openJournal(path string) (*journal, error) {
	//nolint:gosec // G304: the path is next to the output file the caller asked for.
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}

	return &journal{f: f}, nil
}

// removeJournal removes the journal at path, if there is one.
func removeJournal(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}

	return nil
}

// nodeBytes are the nodes as they are stored in a tree cache.
func nodeBytes(nodes []xmss.Node) []byte {
	data := make([]byte, 0, len(nodes)*xmss.NodeSize)
	for i := range nodes {
		data = append(data, nodes[i][:]...)
	}

	return data
}

// add names a run of nodes, whose first node has the index first, as stored, and commits
// that to storage. The nodes must be committed before.
func (j *journal) add(first uint32, nodes []xmss.Node) error {
	var record [journalRecordSize]byte

	binary.LittleEndian.PutUint32(record[:], first)
	binary.LittleEndian.PutUint32(record[4:], uint32(len(nodes)))

	sum := sha256.Sum256(nodeBytes(nodes))
	copy(record[8:], sum[:])

	end, err := j.f.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}

	// A record that a crash cut short is written over: the records are of one size.
	if _, err := j.f.WriteAt(record[:], end-end%journalRecordSize); err != nil {
		return err
	}

	return j.f.Sync()
}

// load reads the runs of the journal from stored, the nodes region of a tree cache
// whose first node has the index first, into nodes, and reports for every node whether
// it was read. A run that is not within the nodes, or whose nodes do not have the hash
// of the journal, is left out: it is hashed again.
func (j *journal) load(first uint32, stored []byte, nodes []xmss.Node) ([]bool, error) {
	data, err := io.ReadAll(io.NewSectionReader(j.f, 0, 1<<62))
	if err != nil {
		return nil, err
	}

	have := make([]bool, len(nodes))

	for ; len(data) >= journalRecordSize; data = data[journalRecordSize:] {
		at := binary.LittleEndian.Uint32(data)
		count := binary.LittleEndian.Uint32(data[4:])

		if at < first || count == 0 || uint64(at-first)+uint64(count) > uint64(len(nodes)) {
			continue
		}

		start := int(at - first)
		run := stored[start*xmss.NodeSize : (start+int(count))*xmss.NodeSize]

		if sum := sha256.Sum256(run); [sha256.Size]byte(data[8:journalRecordSize]) != sum {
			continue
		}

		for i := range int(count) {
			copy(nodes[start+i][:], run[i*xmss.NodeSize:])
			have[start+i] = true
		}
	}

	return have, nil
}

// close closes the journal.
func (j *journal) close() error {
	return j.f.Close()
}
