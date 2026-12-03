package walletdir

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	keystorev4 "github.com/protolambda/go-keystorev4"
	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	// goldenTree is the output tree of the old tool's keystores command for two keys.
	goldenTree = "../cli/testdata/golden/keystores_tree.txt"
	// goldenUmask is the umask the golden tree was captured under.
	goldenUmask os.FileMode = 0o002
)

// testEntry returns an insecure entry with a secret and a public key made of distinct,
// recognisable bytes. Nothing here checks that the two belong together, so no BLS
// derivation is needed. Insecure entries keep the PBKDF2 work negligible.
func testEntry(t *testing.T, seed byte) *keystore.Entry {
	t.Helper()

	var (
		secret [32]byte
		pubkey [48]byte
	)

	for i := range secret {
		secret[i] = seed + byte(i)
	}

	for i := range pubkey {
		pubkey[i] = seed ^ byte(i)
	}

	entry, err := keystore.NewEntry(secret, pubkey, true)
	require.NoError(t, err)

	return entry
}

func testEntries(t *testing.T, seeds ...byte) []*keystore.Entry {
	t.Helper()

	entries := make([]*keystore.Entry, 0, len(seeds))
	for _, seed := range seeds {
		entries = append(entries, testEntry(t, seed))
	}

	return entries
}

// discardLogger returns a logger that drops everything.
func discardLogger() logrus.FieldLogger {
	log := logrus.New()
	log.SetOutput(io.Discard)

	return log
}

// blockedRoot returns the path of a regular file: nothing can be created below it.
func blockedRoot(t *testing.T) string {
	t.Helper()

	path := filepath.Join(t.TempDir(), "blocked")
	require.NoError(t, os.WriteFile(path, []byte("x"), 0o644))

	return path
}

func readFile(t *testing.T, elem ...string) []byte {
	t.Helper()

	data, err := os.ReadFile(filepath.Join(elem...))
	require.NoError(t, err)

	return data
}

// decryptKeystore decrypts an EIP-2335 keystore with a passphrase.
func decryptKeystore(t *testing.T, keystoreJSON, passphrase []byte) []byte {
	t.Helper()

	var ks keystorev4.Keystore

	require.NoError(t, json.Unmarshal(keystoreJSON, &ks))

	secret, err := ks.Decrypt(passphrase)
	require.NoError(t, err)

	return secret
}

// treeNode is one directory or file below a root.
type treeNode struct {
	path string // relative to the root, with forward slashes
	dir  bool
	perm os.FileMode
}

func (n treeNode) kind() string {
	if n.dir {
		return "d"
	}

	return "f"
}

// walkTree lists everything below root, sorted bytewise by path.
func walkTree(t *testing.T, root string) []treeNode {
	t.Helper()

	nodes := make([]treeNode, 0, 32)

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}

		if path == root {
			return nil
		}

		info, err := d.Info()
		if err != nil {
			return err
		}

		if !info.IsDir() && !info.Mode().IsRegular() {
			return fmt.Errorf("%s is neither a directory nor a regular file", path)
		}

		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}

		nodes = append(nodes, treeNode{
			path: filepath.ToSlash(rel),
			dir:  info.IsDir(),
			perm: info.Mode().Perm(),
		})

		return nil
	})
	require.NoError(t, err)

	sort.Slice(nodes, func(i, j int) bool { return nodes[i].path < nodes[j].path })

	return nodes
}

// treeShape lists everything below root as "<d|f> <path>" lines, sorted by path.
func treeShape(t *testing.T, root string) []string {
	t.Helper()

	nodes := walkTree(t, root)
	lines := make([]string, 0, len(nodes))

	for _, node := range nodes {
		lines = append(lines, node.kind()+" "+node.path)
	}

	return lines
}

// effectiveModes returns the permissions a directory created with os.ModePerm and a file
// created with 0644 end up with here, which depends on the umask of the test process and
// on the platform.
func effectiveModes(t *testing.T) (dir, file os.FileMode) {
	t.Helper()

	base := t.TempDir()

	dirPath := filepath.Join(base, "dir")
	require.NoError(t, os.Mkdir(dirPath, os.ModePerm))

	filePath := filepath.Join(base, "file")
	require.NoError(t, os.WriteFile(filePath, nil, 0o644))

	dirInfo, err := os.Stat(dirPath)
	require.NoError(t, err)

	fileInfo, err := os.Stat(filePath)
	require.NoError(t, err)

	return dirInfo.Mode().Perm(), fileInfo.Mode().Perm()
}

// goldenTreeLines returns the tree of the old tool as "<octal mode> <d|f> <path>" lines
// with the public keys of the golden run replaced by those of entries and the modes
// translated from the umask of the golden run to the one of this process.
func goldenTreeLines(t *testing.T, entries []*keystore.Entry) []string {
	t.Helper()

	file, err := os.Open(goldenTree)
	require.NoError(t, err)

	defer func() { require.NoError(t, file.Close()) }()

	type goldenLine struct {
		mode os.FileMode
		kind string
		path string
	}

	var (
		pubkeyPattern = regexp.MustCompile(`0x[0-9a-f]{96}`)
		lines         = make([]goldenLine, 0, 32)
		seen          = make(map[string]struct{}, len(entries))
		goldenPubkeys = make([]string, 0, len(entries))
	)

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		text := strings.TrimSpace(scanner.Text())
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}

		fields := strings.Fields(text)
		require.Len(t, fields, 3, "golden line %q", text)

		mode, err := strconv.ParseUint(fields[0], 8, 32)
		require.NoError(t, err, "golden line %q", text)

		lines = append(lines, goldenLine{mode: os.FileMode(mode), kind: fields[1], path: fields[2]})

		for _, pubkey := range pubkeyPattern.FindAllString(fields[2], -1) {
			if _, ok := seen[pubkey]; !ok {
				seen[pubkey] = struct{}{}

				goldenPubkeys = append(goldenPubkeys, pubkey)
			}
		}
	}

	require.NoError(t, scanner.Err())
	require.Len(t, goldenPubkeys, len(entries), "golden tree and test use the same key count")

	// The n-th smallest golden key becomes the n-th smallest test key.
	entryPubkeys := make([]string, 0, len(entries))
	for _, entry := range entries {
		entryPubkeys = append(entryPubkeys, entry.PubHex())
	}

	sort.Strings(goldenPubkeys)
	sort.Strings(entryPubkeys)

	replacements := make([]string, 0, 2*len(entries))
	for i := range goldenPubkeys {
		replacements = append(replacements, goldenPubkeys[i], entryPubkeys[i])
	}

	replacer := strings.NewReplacer(replacements...)
	dirMode, fileMode := effectiveModes(t)

	for i := range lines {
		lines[i].path = replacer.Replace(lines[i].path)
	}

	sort.Slice(lines, func(i, j int) bool { return lines[i].path < lines[j].path })

	result := make([]string, 0, len(lines))

	for _, line := range lines {
		var requested, effective os.FileMode

		switch line.kind {
		case "d":
			requested, effective = os.ModePerm, dirMode
		case "f":
			requested, effective = 0o644, fileMode
		default:
			require.Failf(t, "unknown kind in golden tree", "%q for %s", line.kind, line.path)
		}

		// The golden mode is the requested mode under the umask of the golden run.
		require.Equal(t, requested&^goldenUmask, line.mode, "golden mode of %s", line.path)

		result = append(result, fmt.Sprintf("%o %s %s", effective, line.kind, line.path))
	}

	return result
}

// stubLayout is a Layout that records how the writer drives it and can fail or run a hook
// at each stage.
type stubLayout struct {
	name        string
	prepareErr  error
	writeErr    error
	finalizeErr error
	onWrite     func(entry *keystore.Entry)

	mu        sync.Mutex
	prepared  []string
	written   map[string][]byte
	finalized [][]*keystore.Entry

	inFlight    atomic.Int32
	maxInFlight atomic.Int32
}

var _ Layout = (*stubLayout)(nil)

func newStubLayout(name string) *stubLayout {
	return &stubLayout{name: name, written: make(map[string][]byte, 8)}
}

func (s *stubLayout) Name() string {
	return s.name
}

func (s *stubLayout) Prepare(root string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.prepared = append(s.prepared, root)

	return s.prepareErr
}

func (s *stubLayout) WriteEntry(_ string, entry *keystore.Entry, keystoreJSON []byte) error {
	current := s.inFlight.Add(1)
	defer s.inFlight.Add(-1)

	for {
		highest := s.maxInFlight.Load()
		if current <= highest || s.maxInFlight.CompareAndSwap(highest, current) {
			break
		}
	}

	if s.onWrite != nil {
		s.onWrite(entry)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	s.written[entry.PubHex()] = keystoreJSON

	return s.writeErr
}

func (s *stubLayout) Finalize(_ string, entries []*keystore.Entry) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.finalized = append(s.finalized, entries)

	return s.finalizeErr
}

func (s *stubLayout) writtenCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()

	return len(s.written)
}

func (s *stubLayout) finalizedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()

	return len(s.finalized)
}

// TestWriterWrite runs the full writer once and checks everything it leaves on disk.
func TestWriterWrite(t *testing.T) {
	const prysmPassword = "prysm wallet password"

	// The first entry has the larger public key: entry order and sorted order differ.
	entries := testEntries(t, 0xb0, 0x20)
	require.Greater(t, entries[0].PubHex(), entries[1].PubHex())

	log, hook := logtest.NewNullLogger()
	root := filepath.Join(t.TempDir(), "nested", "assigned_data")

	w := NewWriter(log, Config{MaxParallel: 2, PrysmPassword: prysmPassword})
	require.NoError(t, w.Write(context.Background(), root, entries))

	t.Run("tree matches the old tool", func(t *testing.T) {
		nodes := walkTree(t, root)
		lines := make([]string, 0, len(nodes))

		for _, node := range nodes {
			lines = append(lines, fmt.Sprintf("%o %s %s", node.perm, node.kind(), node.path))
		}

		assert.Equal(t, goldenTreeLines(t, entries), lines)
	})

	t.Run("keystores", func(t *testing.T) {
		for _, entry := range entries {
			pubHex := entry.PubHex()

			lighthouseKeystore := readFile(t, root, "keys", pubHex, "voting-keystore.json")
			nimbusKeystore := readFile(t, root, "nimbus-keys", pubHex, "keystore.json")
			tekuKeystore := readFile(t, root, "teku-keys", pubHex+".json")

			assert.Equal(t, lighthouseKeystore, nimbusKeystore, "nimbus copy of %s", pubHex)
			assert.Equal(t, lighthouseKeystore, tekuKeystore, "teku copy of %s", pubHex)

			secret := readFile(t, root, "secrets", pubHex)

			assert.Equal(t, entry.Passphrase, string(secret))
			assert.Equal(t, entry.Secret[:], decryptKeystore(t, lighthouseKeystore, secret))

			var ks keystorev4.Keystore

			require.NoError(t, json.Unmarshal(lighthouseKeystore, &ks))
			assert.Equal(t, entry.ID, ks.UUID)
			assert.Equal(t, entry.Pubkey[:], []byte(ks.Pubkey))
		}
	})

	t.Run("secrets", func(t *testing.T) {
		for _, entry := range entries {
			pubHex := entry.PubHex()
			secret := readFile(t, root, "secrets", pubHex)

			assert.Equal(t, secret, readFile(t, root, "teku-secrets", pubHex+".txt"))
			assert.Equal(t, secret, readFile(t, root, "lodestar-secrets", pubHex))
		}
	})

	t.Run("pubkeys in entry order", func(t *testing.T) {
		want := `["` + entries[0].PubHex() + `","` + entries[1].PubHex() + `"]`

		assert.Equal(t, want, string(readFile(t, root, "pubkeys.json")))
	})

	t.Run("prysm wallet", func(t *testing.T) {
		wallet := readFile(t, root, "prysm", "direct", "accounts", "all-accounts.keystore.json")

		var store prysmAccountStore

		require.NoError(t,
			json.Unmarshal(decryptKeystore(t, wallet, []byte(prysmPassword)), &store))

		assert.Equal(t, [][]byte{entries[0].Secret[:], entries[1].Secret[:]}, store.PrivateKeys)
		assert.Equal(t, [][]byte{entries[0].Pubkey[:], entries[1].Pubkey[:]}, store.PublicKeys)

		assert.JSONEq(t, `{"direct_eip_version": "EIP-2335"}`,
			string(readFile(t, root, "prysm", "keymanageropts.json")))
	})

	t.Run("log has the count and the root but no secrets", func(t *testing.T) {
		logged := hook.AllEntries()
		require.NotEmpty(t, logged)

		var found bool

		for _, record := range logged {
			line, err := record.String()
			require.NoError(t, err)

			assert.NotContains(t, line, prysmPassword)

			for _, entry := range entries {
				assert.NotContains(t, line, entry.Passphrase)
			}

			assert.Equal(t, "walletdir", record.Data["package"])

			if record.Level == logrus.InfoLevel && record.Data["root"] == root {
				found = true

				assert.Equal(t, len(entries), record.Data["entries"])
			}
		}

		assert.True(t, found, "no info record with the root")
	})
}

func TestNewWriterLayouts(t *testing.T) {
	w, ok := NewWriter(discardLogger(), Config{MaxParallel: 1, PrysmPassword: "pw"}).(*writer)
	require.True(t, ok)

	names := make([]string, 0, len(w.layouts))
	for _, layout := range w.layouts {
		names = append(names, layout.Name())
	}

	assert.Equal(t,
		[]string{"lighthouse", "nimbus", "teku", "lodestar", "pubkeys", "prysm"}, names)

	wallet, ok := w.layouts[len(w.layouts)-1].(*prysm)
	require.True(t, ok)
	assert.Equal(t, "pw", wallet.password)
}

func TestWriterOutputLocation(t *testing.T) {
	tests := []struct {
		name string
		// setup prepares the root below base and returns it.
		setup   func(t *testing.T, base string) string
		wantErr error // nil: the write succeeds
		anyErr  bool  // an error other than wantErr is expected
		// wantShape is the tree expected below the root afterwards.
		wantShape []string
	}{
		{
			name: "missing root is created",
			setup: func(_ *testing.T, base string) string {
				return filepath.Join(base, "a", "b")
			},
			wantShape: []string{"d lodestar-secrets", "f pubkeys.json"},
		},
		{
			name: "empty root is used",
			setup: func(t *testing.T, base string) string {
				t.Helper()

				root := filepath.Join(base, "out")
				require.NoError(t, os.Mkdir(root, os.ModePerm))

				return root
			},
			wantShape: []string{"d lodestar-secrets", "f pubkeys.json"},
		},
		{
			name: "root with a file is refused",
			setup: func(t *testing.T, base string) string {
				t.Helper()

				root := filepath.Join(base, "out")
				require.NoError(t, os.Mkdir(root, os.ModePerm))
				require.NoError(t, os.WriteFile(filepath.Join(root, "keep"), []byte("x"), 0o644))

				return root
			},
			wantErr:   ErrOutputExists,
			wantShape: []string{"f keep"},
		},
		{
			name: "root with an empty directory is refused",
			setup: func(t *testing.T, base string) string {
				t.Helper()

				root := filepath.Join(base, "out")
				require.NoError(t, os.MkdirAll(filepath.Join(root, "keys"), os.ModePerm))

				return root
			},
			wantErr:   ErrOutputExists,
			wantShape: []string{"d keys"},
		},
		{
			name: "root that is a file is an error",
			setup: func(t *testing.T, _ string) string {
				t.Helper()

				return blockedRoot(t)
			},
			anyErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			root := tt.setup(t, t.TempDir())

			// Real layouts without the Prysm wallet, whose key derivation is slow.
			w := newWriter(discardLogger(), Config{MaxParallel: 1}, &lodestar{}, &pubkeys{})
			err := w.Write(context.Background(), root, nil)

			switch {
			case tt.anyErr:
				require.Error(t, err)
				require.NotErrorIs(t, err, ErrOutputExists)

				return
			case tt.wantErr != nil:
				require.ErrorIs(t, err, tt.wantErr)
				assert.EqualError(t, err, "output for assignments already exists! Aborting")
			default:
				require.NoError(t, err)
			}

			assert.Equal(t, tt.wantShape, treeShape(t, root))
		})
	}
}

func TestWriterInvalidInput(t *testing.T) {
	tests := []struct {
		name        string
		maxParallel int
		entries     func(t *testing.T) []*keystore.Entry
		wantErr     string
	}{
		{
			name:        "zero parallelism",
			maxParallel: 0,
			entries:     func(t *testing.T) []*keystore.Entry { t.Helper(); return testEntries(t, 1) },
			wantErr:     "invalid max parallel 0",
		},
		{
			name:        "negative parallelism",
			maxParallel: -3,
			entries:     func(t *testing.T) []*keystore.Entry { t.Helper(); return testEntries(t, 1) },
			wantErr:     "invalid max parallel -3",
		},
		{
			name:        "missing entry",
			maxParallel: 1,
			entries: func(t *testing.T) []*keystore.Entry {
				t.Helper()

				return []*keystore.Entry{testEntry(t, 1), nil}
			},
			wantErr: "keystore entry 1 is missing",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layout := newStubLayout("stub")
			root := filepath.Join(t.TempDir(), "out")

			w := newWriter(discardLogger(), Config{MaxParallel: tt.maxParallel}, layout)
			err := w.Write(context.Background(), root, tt.entries(t))

			require.EqualError(t, err, tt.wantErr)
			assert.NoDirExists(t, root)
			assert.Empty(t, layout.prepared)
		})
	}
}

func TestWriterCancelled(t *testing.T) {
	t.Run("before the write", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		layout := newStubLayout("stub")
		root := filepath.Join(t.TempDir(), "out")

		w := newWriter(discardLogger(), Config{MaxParallel: 2}, layout)
		err := w.Write(ctx, root, testEntries(t, 1, 2))

		require.ErrorIs(t, err, context.Canceled)
		assert.NoDirExists(t, root)
		assert.Empty(t, layout.prepared)
		assert.Zero(t, layout.writtenCount())
		assert.Zero(t, layout.finalizedCount())
	})

	t.Run("between entries", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		layout := newStubLayout("stub")
		layout.onWrite = func(*keystore.Entry) { cancel() }

		w := newWriter(discardLogger(), Config{MaxParallel: 1}, layout)
		err := w.Write(ctx, filepath.Join(t.TempDir(), "out"), testEntries(t, 1, 2, 3, 4, 5))

		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, layout.writtenCount(), "entries after the cancellation are skipped")
		assert.Zero(t, layout.finalizedCount())
	})

	t.Run("during the last entry", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		layout := newStubLayout("stub")
		layout.onWrite = func(*keystore.Entry) { cancel() }

		w := newWriter(discardLogger(), Config{MaxParallel: 1}, layout)
		err := w.Write(ctx, filepath.Join(t.TempDir(), "out"), testEntries(t, 1))

		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, layout.writtenCount())
		assert.Zero(t, layout.finalizedCount())
	})
}

func TestWriterLayoutError(t *testing.T) {
	errStage := errors.New("stage failed")

	tests := []struct {
		name            string
		configure       func(failing *stubLayout)
		wantErr         string
		wantWritten     int // entries the layout before the failing one received
		wantFinalized   int // Finalize calls on the layout before the failing one
		wantLastWritten int // entries the layout after the failing one received
	}{
		{
			name:      "prepare",
			configure: func(failing *stubLayout) { failing.prepareErr = errStage },
			wantErr:   "failed to prepare failing layout: stage failed",
		},
		{
			name:        "write entry",
			configure:   func(failing *stubLayout) { failing.writeErr = errStage },
			wantErr:     "to failing layout: stage failed",
			wantWritten: 1,
		},
		{
			name:            "finalize",
			configure:       func(failing *stubLayout) { failing.finalizeErr = errStage },
			wantErr:         "failed to finalize failing layout: stage failed",
			wantWritten:     3,
			wantFinalized:   1,
			wantLastWritten: 3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			healthy := newStubLayout("healthy")
			failing := newStubLayout("failing")
			last := newStubLayout("last")

			tt.configure(failing)

			w := newWriter(discardLogger(), Config{MaxParallel: 1}, healthy, failing, last)
			err := w.Write(context.Background(), filepath.Join(t.TempDir(), "out"),
				testEntries(t, 1, 2, 3))

			require.ErrorIs(t, err, errStage)
			assert.Contains(t, err.Error(), tt.wantErr)

			assert.Equal(t, tt.wantWritten, healthy.writtenCount())
			assert.Equal(t, tt.wantFinalized, healthy.finalizedCount())
			assert.Equal(t, tt.wantLastWritten, last.writtenCount())
			assert.Zero(t, last.finalizedCount(), "the stage stops at the failing layout")
		})
	}
}

func TestWriterEntryErrorNamesThePubkey(t *testing.T) {
	failing := newStubLayout("failing")
	failing.writeErr = errors.New("disk full")

	entries := testEntries(t, 7)

	w := newWriter(discardLogger(), Config{MaxParallel: 1}, failing)
	err := w.Write(context.Background(), filepath.Join(t.TempDir(), "out"), entries)

	require.EqualError(t, err,
		"failed to write "+entries[0].PubHex()+" to failing layout: disk full")
	assert.NotContains(t, err.Error(), entries[0].Passphrase)
}

// TestWriterDrivesLayouts checks the contract between the writer and its layouts: one
// Prepare, every entry to every layout with the same keystore bytes, one Finalize with
// the entries in order, and never more than MaxParallel entries at once.
func TestWriterDrivesLayouts(t *testing.T) {
	tests := []struct {
		name        string
		maxParallel int
		entries     int
	}{
		{name: "no entries", maxParallel: 4, entries: 0},
		{name: "sequential", maxParallel: 1, entries: 9},
		{name: "parallel", maxParallel: 4, entries: 40},
		{name: "more workers than entries", maxParallel: 64, entries: 3},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			seeds := make([]byte, 0, tt.entries)
			for i := range tt.entries {
				seeds = append(seeds, byte(i+1))
			}

			entries := testEntries(t, seeds...)
			first := newStubLayout("first")
			second := newStubLayout("second")
			root := filepath.Join(t.TempDir(), "out")

			w := newWriter(discardLogger(), Config{MaxParallel: tt.maxParallel}, first, second)
			require.NoError(t, w.Write(context.Background(), root, entries))

			assert.DirExists(t, root)

			for _, layout := range []*stubLayout{first, second} {
				assert.Equal(t, []string{root}, layout.prepared)
				assert.Len(t, layout.written, tt.entries)
				require.Len(t, layout.finalized, 1)
				assert.Equal(t, entries, layout.finalized[0])
				assert.LessOrEqual(t, int(layout.maxInFlight.Load()), tt.maxParallel)
			}

			for _, entry := range entries {
				keystoreJSON := first.written[entry.PubHex()]

				require.NotEmpty(t, keystoreJSON)
				assert.Equal(t, keystoreJSON, second.written[entry.PubHex()],
					"every layout gets the same encryption of an entry")
				assert.Equal(t, entry.Secret[:],
					decryptKeystore(t, keystoreJSON, []byte(entry.Passphrase)))
			}
		})
	}
}
