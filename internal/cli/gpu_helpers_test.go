package cli

import (
	"bytes"
	"context"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
)

// deviceCounts counts what the commands do with the devices that share it.
type deviceCounts struct {
	// opened is the number of workers opened, closed the number of Close calls.
	opened atomic.Int64
	closed atomic.Int64
	// closedAgain is the number of Close calls on a worker that was closed before.
	closedAgain atomic.Int64
	// trees is the number of trees hashed.
	trees atomic.Int64

	mu      sync.Mutex
	heights []int
}

// requireAllClosedOnce checks that every opened worker was closed, and only once.
func (c *deviceCounts) requireAllClosedOnce(t *testing.T) {
	t.Helper()

	require.Equal(t, c.opened.Load(), c.closed.Load(), "opened and closed workers")
	require.Zero(t, c.closedAgain.Load(), "workers closed twice")
}

// openedHeights returns the subtree heights the devices were asked to open with.
func (c *deviceCounts) openedHeights() []int {
	c.mu.Lock()
	defer c.mu.Unlock()

	return append([]int{}, c.heights...)
}

// countingDevice is a harness around the reference device of gputest: the hashing is
// the reference implementation's, the harness counts the calls and can make the
// device behave like a GPU in trouble.
type countingDevice struct {
	gpu.Device

	counts *deviceCounts
	// defaultHeight, if set, is the subtree height of a worker opened without one,
	// as every backend has its own.
	defaultHeight int
	// openErr, if set, is why the device does not open.
	openErr error
	// beforeTree, if set, is called before every tree is hashed.
	beforeTree func()
	// corruptRoot makes the workers return a wrong tree root, as a faulty GPU would.
	corruptRoot bool
}

var _ gpu.Device = (*countingDevice)(nil)

func newCountingDevice(counts *deviceCounts, info gpu.Info) *countingDevice {
	return &countingDevice{Device: gputest.NewReferenceDevice(info), counts: counts}
}

func (d *countingDevice) Open(
	ctx context.Context, log logrus.FieldLogger, opts gpu.Options,
) (gpu.Worker, error) {
	d.counts.mu.Lock()
	d.counts.heights = append(d.counts.heights, opts.SubtreeHeight)
	d.counts.mu.Unlock()

	if d.openErr != nil {
		return nil, d.openErr
	}

	if opts.SubtreeHeight == 0 {
		opts.SubtreeHeight = d.defaultHeight
	}

	worker, err := d.Device.Open(ctx, log, opts)
	if err != nil {
		return nil, err
	}

	d.counts.opened.Add(1)

	return &countingWorker{Worker: worker, device: d}, nil
}

type countingWorker struct {
	gpu.Worker

	device *countingDevice
	closes atomic.Int64
}

var _ gpu.Worker = (*countingWorker)(nil)

func (w *countingWorker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	if w.device.beforeTree != nil {
		w.device.beforeTree()
	}

	result, err := w.Worker.HashTree(ctx, job)
	if err != nil {
		return nil, err
	}

	w.device.counts.trees.Add(1)

	if w.device.corruptRoot {
		result.Root[0] ^= 1
	}

	return result, nil
}

func (w *countingWorker) Close() error {
	w.device.counts.closed.Add(1)

	if w.closes.Add(1) > 1 {
		w.device.counts.closedAgain.Add(1)
	}

	return w.Worker.Close()
}

// cliResult is what an in-process run of the CLI printed and returned.
type cliResult struct {
	stdout string
	stderr string
	code   int
	// registries is how often the command asked for the GPU registry.
	registries int
}

// runWithProviders runs the CLI in-process with a GPU registry over providers in
// place of the backends of this build.
func runWithProviders(ctx context.Context, providers []gpu.Provider, args ...string) cliResult {
	var (
		stdout, stderr bytes.Buffer
		res            cliResult
	)

	r := newRoot(&stderr)
	r.registry = func(log logrus.FieldLogger) gpu.Registry {
		res.registries++

		return gpu.NewRegistry(log, providers...)
	}

	res.code = r.run(ctx, args, &stdout)
	res.stdout, res.stderr = stdout.String(), stderr.String()

	return res
}

// splitLines returns the lines of text, which ends with a newline.
func splitLines(text string) []string {
	return strings.Split(strings.TrimSuffix(text, "\n"), "\n")
}
