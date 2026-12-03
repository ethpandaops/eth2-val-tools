// Package walletdir writes validator keystores to disk in the directory layouts the
// consensus clients read: Lighthouse, Nimbus, Teku, Lodestar and Prysm, plus a list of
// the public keys.
package walletdir

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sirupsen/logrus"
	"golang.org/x/sync/errgroup"

	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
)

const (
	// dirMode is the mode directories are created with, before the umask applies.
	dirMode = os.ModePerm
	// fileMode is the mode keystore and secret files are created with. Containers that
	// read the output as another user depend on the files being world-readable.
	fileMode os.FileMode = 0o644
)

// ErrOutputExists is returned by Writer.Write when the output directory already has
// content: keystores are never mixed into, or written over, an earlier run.
var ErrOutputExists = errors.New("output for assignments already exists! Aborting")

// Layout writes one validator client's view of the entries below root.
type Layout interface {
	// Name identifies the layout in errors.
	Name() string
	// Prepare creates the layout's directories.
	Prepare(root string) error
	// WriteEntry stores one entry; keystoreJSON is its encrypted EIP-2335 keystore.
	// Called concurrently for different entries.
	WriteEntry(root string, entry *keystore.Entry, keystoreJSON []byte) error
	// Finalize runs once after all entries, for files covering all of them.
	Finalize(root string, entries []*keystore.Entry) error
}

// Config configures a Writer.
type Config struct {
	// MaxParallel is the number of entries encrypted and written at the same time.
	MaxParallel int
	// PrysmPassword encrypts the Prysm wallet.
	PrysmPassword string
}

// Writer writes keystore entries to a directory in the layouts of all supported clients.
type Writer interface {
	// Write creates root and writes every layout of entries below it. It returns
	// ErrOutputExists, and writes nothing, if root exists and is not empty.
	Write(ctx context.Context, root string, entries []*keystore.Entry) error
}

type writer struct {
	log     logrus.FieldLogger
	cfg     Config
	layouts []Layout
}

var _ Writer = (*writer)(nil)

// NewWriter creates a Writer for the layouts of Lighthouse, Nimbus, Teku and Lodestar,
// the public key list and the Prysm wallet.
func NewWriter(log logrus.FieldLogger, cfg Config) Writer {
	return newWriter(log, cfg,
		&lighthouse{},
		&nimbus{},
		&teku{},
		&lodestar{},
		&pubkeys{},
		&prysm{password: cfg.PrysmPassword},
	)
}

func newWriter(log logrus.FieldLogger, cfg Config, layouts ...Layout) *writer {
	return &writer{
		log:     log.WithField("package", "walletdir"),
		cfg:     cfg,
		layouts: layouts,
	}
}

// Write implements Writer.
func (w *writer) Write(ctx context.Context, root string, entries []*keystore.Entry) error {
	if w.cfg.MaxParallel <= 0 {
		return fmt.Errorf("invalid max parallel %d", w.cfg.MaxParallel)
	}

	for i, entry := range entries {
		if entry == nil {
			return fmt.Errorf("keystore entry %d is missing", i)
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	if err := requireEmpty(root); err != nil {
		return err
	}

	w.log.WithFields(logrus.Fields{
		"entries": len(entries),
		"root":    root,
	}).Info("writing validator keystores")

	if err := makeDir(root); err != nil {
		return err
	}

	for _, layout := range w.layouts {
		if err := layout.Prepare(root); err != nil {
			return fmt.Errorf("failed to prepare %s layout: %w", layout.Name(), err)
		}
	}

	if err := w.writeEntries(ctx, root, entries); err != nil {
		return err
	}

	for _, layout := range w.layouts {
		if err := ctx.Err(); err != nil {
			return err
		}

		if err := layout.Finalize(root, entries); err != nil {
			return fmt.Errorf("failed to finalize %s layout: %w", layout.Name(), err)
		}
	}

	return nil
}

// writeEntries encrypts every entry once and hands the keystore to every layout, with at
// most MaxParallel entries in flight. It stops at the first error or when ctx is done.
func (w *writer) writeEntries(ctx context.Context, root string, entries []*keystore.Entry) error {
	group, groupCtx := errgroup.WithContext(ctx)
	group.SetLimit(w.cfg.MaxParallel)

	for _, entry := range entries {
		// Go blocks while MaxParallel entries are in flight, so a failure or a
		// cancellation is noticed here before the next entry starts.
		if groupCtx.Err() != nil {
			break
		}

		group.Go(func() error {
			if err := groupCtx.Err(); err != nil {
				return err
			}

			return w.writeEntry(root, entry)
		})
	}

	if err := group.Wait(); err != nil {
		return err
	}

	// The loop above may have stopped early without any task reporting it.
	return ctx.Err()
}

func (w *writer) writeEntry(root string, entry *keystore.Entry) error {
	// Encrypt uses a new salt and IV on every call: every layout gets the same bytes.
	keystoreJSON, err := entry.Encrypt()
	if err != nil {
		return fmt.Errorf("failed to encrypt keystore %s: %w", entry.PubHex(), err)
	}

	for _, layout := range w.layouts {
		if err := layout.WriteEntry(root, entry, keystoreJSON); err != nil {
			return fmt.Errorf("failed to write %s to %s layout: %w",
				entry.PubHex(), layout.Name(), err)
		}
	}

	return nil
}

// requireEmpty returns ErrOutputExists if root exists and has content.
func requireEmpty(root string) error {
	content, err := os.ReadDir(root)

	switch {
	case errors.Is(err, os.ErrNotExist):
		return nil
	case err != nil:
		return fmt.Errorf("failed to read output directory: %w", err)
	case len(content) > 0:
		return ErrOutputExists
	default:
		return nil
	}
}

// makeDir creates the directory at the joined path, and its parents, with dirMode.
func makeDir(elem ...string) error {
	if err := os.MkdirAll(filepath.Join(elem...), dirMode); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	return nil
}

// writeFile writes data to the file at the joined path with fileMode.
func writeFile(data []byte, elem ...string) error {
	if err := os.WriteFile(filepath.Join(elem...), data, fileMode); err != nil {
		return fmt.Errorf("failed to write file: %w", err)
	}

	return nil
}
