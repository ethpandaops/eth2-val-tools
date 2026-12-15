//go:build (linux || windows) && (amd64 || arm64)

package cuda

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// testLog returns a logger that formats every level and writes nowhere.
func testLog() logrus.FieldLogger {
	log := logrus.New()
	log.SetOutput(io.Discard)
	log.SetLevel(logrus.DebugLevel)

	return log
}

// testSeed derives a VRF seed from a label.
func testSeed(label string) [32]byte {
	return sha256.Sum256([]byte(label))
}

// requireDevices lists the CUDA devices of the machine and skips the test when it has
// no usable NVIDIA GPU.
func requireDevices(t *testing.T) []gpu.Device {
	t.Helper()

	provider := NewProvider(testLog())
	if err := provider.Available(); err != nil {
		t.Skipf("no cuda gpu: %v", err)
	}

	devices, err := provider.Devices(t.Context())
	require.NoError(t, err)

	if len(devices) == 0 {
		t.Skip("no cuda gpu: the nvidia driver lists no device")
	}

	return devices
}

// openWorker opens a worker on the first device and closes it when the test ends.
func openWorker(t *testing.T, subtreeHeight int) gpu.Worker {
	t.Helper()

	worker, err := requireDevices(t)[0].Open(
		t.Context(), testLog(), gpu.Options{SubtreeHeight: subtreeHeight})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, worker.Close()) })

	return worker
}

// requireKey hashes the key of seed over slots on worker, through the verifying device
// hasher, and compares it with the one the CPU computes.
func requireKey(t *testing.T, worker gpu.Worker, seed [32]byte, slots pq.Range) {
	t.Helper()

	// The hasher is not closed: that would close the worker.
	got, err := vrf.NewDeviceHasher(worker).Key(t.Context(), seed, slots)
	require.NoError(t, err)

	want, err := vrf.ComputeKey(t.Context(), seed, slots)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

// requireNodes hashes job on worker and compares its nodes with the reference worker's.
func requireNodes(t *testing.T, worker gpu.Worker, job gpu.TreeJob) {
	t.Helper()

	got, err := worker.HashTree(t.Context(), job)
	require.NoError(t, err)

	want, err := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight()).
		HashTree(t.Context(), job)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

func TestConformance(t *testing.T) {
	device := requireDevices(t)[0]

	gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
		return device.Open(t.Context(), testLog(), gpu.Options{SubtreeHeight: subtreeHeight})
	})
}

func TestProvider(t *testing.T) {
	provider := NewProvider(testLog())
	require.Equal(t, gpu.BackendCUDA, provider.Backend())

	devices := requireDevices(t)

	for i, device := range devices {
		info := device.Info()

		assert.Equal(t, gpu.BackendCUDA, info.Backend)
		assert.Equal(t, i, info.Index)
		assert.Equal(t, fmt.Sprintf("cuda:%d", i), info.ID())
		assert.Equal(t, "NVIDIA", info.Vendor)
		assert.NotEmpty(t, info.Name)
		assert.NotContains(t, info.Name, "\x00")
		assert.NotZero(t, info.Memory)
	}

	// A second listing describes the same devices.
	again, err := provider.Devices(t.Context())
	require.NoError(t, err)
	require.Len(t, again, len(devices))

	for i := range devices {
		assert.Equal(t, devices[i].Info(), again[i].Info())
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, err = provider.Devices(ctx)
	require.ErrorIs(t, err, context.Canceled)
}

func TestOpenEveryDevice(t *testing.T) {
	for _, device := range requireDevices(t) {
		t.Run(device.Info().ID(), func(t *testing.T) {
			worker, err := device.Open(t.Context(), testLog(), gpu.Options{})
			require.NoError(t, err)
			require.NotNil(t, worker)

			assert.Equal(t, device.Info(), worker.Info())
			assert.Equal(t, DefaultSubtreeHeight, worker.SubtreeHeight())

			requireKey(t, worker, testSeed("every device"), pq.Range{Last: 1<<20 - 1})
			require.NoError(t, worker.Close())
		})
	}
}

func TestOpenRejects(t *testing.T) {
	device := requireDevices(t)[0]

	for _, height := range []int{-1, gpu.MinSubtreeHeight - 1, gpu.MaxSubtreeHeight + 1, 64} {
		t.Run(fmt.Sprintf("subtree height %d", height), func(t *testing.T) {
			worker, err := device.Open(t.Context(), testLog(), gpu.Options{SubtreeHeight: height})
			require.ErrorContains(t, err, fmt.Sprintf("invalid gpu subtree height %d", height))
			require.Nil(t, worker)
		})
	}

	t.Run("cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		worker, err := device.Open(ctx, testLog(), gpu.Options{})
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, worker)
	})

	t.Run("highest subtree height", func(t *testing.T) {
		worker, err := device.Open(t.Context(), testLog(),
			gpu.Options{SubtreeHeight: gpu.MaxSubtreeHeight})
		require.NoError(t, err)
		assert.Equal(t, gpu.MaxSubtreeHeight, worker.SubtreeHeight())

		// One kernel thread hashes a whole node of the job and the reduce kernel does
		// not run.
		requireNodes(t, worker, gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed("highest")),
			Height: gpu.MaxSubtreeHeight,
			First:  1<<16 - 2,
			Count:  2,
		})
		require.NoError(t, worker.Close())
	})
}

func TestHashTreeRejects(t *testing.T) {
	const subtreeHeight = 12

	worker := openWorker(t, subtreeHeight)
	prefix := vrf.KernelPrefix(testSeed("rejects"))

	tests := []struct {
		name string
		job  gpu.TreeJob
		want string
	}{
		{"layer below the subtrees", gpu.TreeJob{Height: 11, Count: 1}, "invalid layer height 11"},
		{"negative height", gpu.TreeJob{Height: -3, Count: 1}, "invalid layer height -3"},
		{"layer above the tree", gpu.TreeJob{Height: 33, Count: 1}, "invalid layer height 33"},
		{"no nodes", gpu.TreeJob{Height: 14}, "invalid nodes"},
		{"negative number of nodes", gpu.TreeJob{Height: 14, Count: -1}, "invalid nodes"},
		{"first node past the layer", gpu.TreeJob{Height: 14, First: 1 << 18, Count: 1},
			"invalid nodes"},
		{"nodes past the end of the layer", gpu.TreeJob{Height: 14, First: 1<<18 - 1, Count: 2},
			"invalid nodes"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			test.job.Prefix = prefix

			result, err := worker.HashTree(t.Context(), test.job)
			require.ErrorContains(t, err, test.want)
			require.Nil(t, result)
		})
	}

	// The worker hashes on after every rejected job.
	requireKey(t, worker, testSeed("rejects"), pq.Range{Last: 1<<24 - 1})
}

func TestDefaultSubtreeHeight(t *testing.T) {
	worker := openWorker(t, 0)
	require.Equal(t, DefaultSubtreeHeight, worker.SubtreeHeight())

	// Ranges in falling and rising order: the node buffer is reallocated every time
	// but the last, which has the size of the one before.
	for _, last := range []uint32{1<<24 - 1, 1<<20 - 1, 1<<22 - 1, 1<<22 - 1} {
		t.Run(fmt.Sprintf("%d slots", uint64(last)+1), func(t *testing.T) {
			requireKey(t, worker, testSeed("default height"), pq.Range{Last: last})
		})
	}
}

func TestTwoWorkersOnOneDevice(t *testing.T) {
	const rounds = 3

	slots := pq.Range{First: 1 << 30, Last: 1<<30 + 1<<22 - 1}
	workers := []gpu.Worker{openWorker(t, 10), openWorker(t, 11)}

	type outcome struct {
		key vrf.Key
		err error
	}

	outcomes := make([][]outcome, len(workers))

	var wg sync.WaitGroup

	for i, worker := range workers {
		outcomes[i] = make([]outcome, rounds)

		wg.Go(func() {
			hasher := vrf.NewDeviceHasher(worker)

			for round := range rounds {
				seed := testSeed(fmt.Sprintf("two workers %d", round))
				key, err := hasher.Key(t.Context(), seed, slots)
				outcomes[i][round] = outcome{key: key, err: err}
			}
		})
	}

	wg.Wait()

	for round := range rounds {
		want, err := vrf.ComputeKey(t.Context(), testSeed(fmt.Sprintf("two workers %d", round)), slots)
		require.NoError(t, err)

		for i := range workers {
			require.NoError(t, outcomes[i][round].err)
			require.Equal(t, want, outcomes[i][round].key, "worker %d round %d", i, round)
		}
	}
}

func TestConcurrentHashTree(t *testing.T) {
	const callers = 8

	worker := openWorker(t, gpu.MinSubtreeHeight)
	heights := []int{11, 13, 10, 12}

	jobs := make([]gpu.TreeJob, callers)
	results := make([]*gpu.TreeResult, callers)
	errs := make([]error, callers)

	var wg sync.WaitGroup

	for i := range callers {
		jobs[i] = gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed(fmt.Sprintf("concurrent %d", i))),
			Height: heights[i%len(heights)],
			First:  uint64(100 * i),
			Count:  1 + i%3,
		}

		wg.Go(func() {
			results[i], errs[i] = worker.HashTree(t.Context(), jobs[i])
		})
	}

	wg.Wait()

	reference := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight())

	for i := range callers {
		require.NoError(t, errs[i])

		want, err := reference.HashTree(t.Context(), jobs[i])
		require.NoError(t, err)
		require.Equal(t, want, results[i], "caller %d", i)
	}
}

// expiringContext is a context that reports no error for a number of Err calls and
// context.Canceled from then on. Its Done channel never closes, so a job is cancelled
// exactly where the worker thread asks for the error the given time.
type expiringContext struct {
	context.Context

	calls atomic.Int32
}

func (c *expiringContext) Err() error {
	if c.calls.Add(-1) < 0 {
		return context.Canceled
	}

	return c.Context.Err()
}

func TestCancelBetweenLaunches(t *testing.T) {
	// Err is asked once by HashTree, once at the start of the job on the worker thread
	// and once before each of the subtree launches. The job is stopped before every
	// launch in turn; with one answer more it runs to its end.
	const answers = 2 + subtreeParts

	// A job of the smallest number of subtrees that is split into all its launches.
	worker := openWorker(t, gpu.MinSubtreeHeight)
	slots := pq.Range{Last: 1<<22 - 1}
	job := gpu.TreeJob{
		Prefix: vrf.KernelPrefix(testSeed("between launches")),
		Height: gpu.MaxSubtreeHeight,
		First:  5,
		Count:  subtreeParts * gpu.MinPartSubtrees >> (gpu.MaxSubtreeHeight - gpu.MinSubtreeHeight),
	}

	for calls := int32(1); calls <= answers; calls++ {
		t.Run(fmt.Sprintf("%d calls", calls), func(t *testing.T) {
			ctx := &expiringContext{Context: t.Context()}
			ctx.calls.Store(calls)

			result, err := worker.HashTree(ctx, job)

			if calls == answers {
				require.NoError(t, err)
				require.NotNil(t, result)

				return
			}

			require.ErrorIs(t, err, context.Canceled)
			require.Nil(t, result)

			// The stopped job left part of level 0 unwritten: the next one is complete.
			requireKey(t, worker, testSeed("between launches"), slots)
		})
	}
}

func TestCancelDuringJob(t *testing.T) {
	worker := openWorker(t, 0)
	job := gpu.TreeJob{
		Prefix: vrf.KernelPrefix(testSeed("cancel during job")),
		Height: 16,
		Count:  1 << 10,
	}

	// The job is cancelled at different points of its run. Whether a call still
	// finishes depends on the speed of the device: both outcomes are valid, a third
	// one is not.
	for _, after := range []time.Duration{0, 200 * time.Microsecond, 2 * time.Millisecond} {
		t.Run(after.String(), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			timer := time.AfterFunc(after, cancel)

			defer timer.Stop()
			defer cancel()

			result, err := worker.HashTree(ctx, job)
			if err != nil {
				require.ErrorIs(t, err, context.Canceled)
				require.Nil(t, result)

				return
			}

			require.Len(t, result.Nodes, job.Count)
		})
	}

	// The worker stopped the cancelled jobs and hashes correctly afterwards.
	requireKey(t, worker, testSeed("after cancel"), pq.Range{Last: 1<<22 - 1})
}

func TestClose(t *testing.T) {
	device := requireDevices(t)[0]
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed("close")), Height: 12, Count: 4}

	t.Run("idempotent", func(t *testing.T) {
		worker, err := device.Open(t.Context(), testLog(), gpu.Options{})
		require.NoError(t, err)

		_, err = worker.HashTree(t.Context(), job)
		require.NoError(t, err)

		require.NoError(t, worker.Close())
		require.NoError(t, worker.Close())

		result, err := worker.HashTree(t.Context(), job)
		require.ErrorIs(t, err, errClosed)
		require.Nil(t, result)

		require.NoError(t, worker.Close())
	})

	t.Run("without a job", func(t *testing.T) {
		worker, err := device.Open(t.Context(), testLog(), gpu.Options{})
		require.NoError(t, err)
		require.NoError(t, worker.Close())
	})

	t.Run("while callers hash", func(t *testing.T) {
		const callers = 4

		worker, err := device.Open(t.Context(), testLog(), gpu.Options{})
		require.NoError(t, err)

		started := make(chan struct{}, callers)
		failures := make(chan error, callers)

		var wg sync.WaitGroup

		for range callers {
			wg.Go(func() {
				signalled := false

				for {
					result, err := worker.HashTree(t.Context(), job)
					if err != nil {
						if !errors.Is(err, errClosed) {
							failures <- err
						}

						return
					}

					if len(result.Nodes) != job.Count {
						failures <- fmt.Errorf("got %d nodes", len(result.Nodes))

						return
					}

					if !signalled {
						signalled = true
						started <- struct{}{}
					}
				}
			})
		}

		for range callers {
			<-started
		}

		require.NoError(t, worker.Close())
		wg.Wait()
		close(failures)

		for err := range failures {
			require.NoError(t, err)
		}
	})
}

func TestGoString(t *testing.T) {
	tests := []struct {
		name   string
		buffer []byte
		want   string
	}{
		{"terminated", []byte("NVIDIA GeForce\x00\x00garbage"), "NVIDIA GeForce"},
		{"not terminated", []byte("full"), "full"},
		{"empty", []byte{0, 0}, ""},
		{"nil", nil, ""},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.want, goString(test.buffer))
		})
	}
}

// xmssJob is a leanXMSS job for nodes of the key of a labelled seed over leaves.
func xmssJob(t *testing.T, label string, leaves pq.Range, first uint32, count int) gpu.XMSSJob {
	t.Helper()

	tree, err := xmss.NewTree(testSeed(label), leaves)
	require.NoError(t, err)

	return gpu.XMSSJob{Key: tree.KernelKey(), First: first, Count: count}
}

// requireXMSS hashes job on worker and compares its nodes with the reference worker's,
// which hashes them with the tree of the xmss package.
func requireXMSS(t *testing.T, worker gpu.Worker, job gpu.XMSSJob) {
	t.Helper()

	got, err := worker.HashXMSS(t.Context(), job)
	require.NoError(t, err)

	want, err := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight()).
		HashXMSS(t.Context(), job)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

func TestHashXMSS(t *testing.T) {
	worker := openWorker(t, 0)

	tests := []struct {
		name   string
		leaves pq.Range
		first  uint32
		count  int
	}{
		{"first node", pq.FullRange, 0, 1},
		{"nodes in the middle of the tree", pq.FullRange, 0x2a5c37, 5},
		{"last nodes of the tree", pq.FullRange, 1<<22 - 3, 3},
		{"pruned key", pq.Range{First: 5000, Last: 1 << 20}, 5, 16},
		{"the same buffer again", pq.Range{First: 5000, Last: 1 << 20}, 100, 16},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			requireXMSS(t, worker, xmssJob(t, "xmss "+test.name, test.leaves, test.first, test.count))
		})
	}

	t.Run("rejects", func(t *testing.T) {
		for _, job := range []gpu.XMSSJob{
			{}, {Count: -1}, {Count: gpu.MaxXMSSNodes + 1}, {First: 1 << 22, Count: 1},
			{First: 1<<22 - 1, Count: 2},
		} {
			result, err := worker.HashXMSS(t.Context(), job)
			require.ErrorContains(t, err, "leanXMSS nodes")
			require.Nil(t, result)
		}
	})

	t.Run("cancelled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		result, err := worker.HashXMSS(ctx, xmssJob(t, "cancelled", pq.FullRange, 0, 1))
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, result)
	})

	// Trees and leanXMSS keys are hashed by one worker in turn.
	requireKey(t, worker, testSeed("after xmss"), pq.Range{Last: 1<<20 - 1})
	requireXMSS(t, worker, xmssJob(t, "after a tree", pq.FullRange, 77, 2))
}

// TestHashXMSSLargestJob hashes a job of the highest number of nodes, 2^22 leaves, and
// checks the nodes at its ends and in its middle.
func TestHashXMSSLargestJob(t *testing.T) {
	worker := openWorker(t, 0)
	job := xmssJob(t, "largest job", pq.FullRange, 1<<21, gpu.MaxXMSSNodes)

	got, err := worker.HashXMSS(t.Context(), job)
	require.NoError(t, err)
	require.Len(t, got.Nodes, gpu.MaxXMSSNodes)

	tree := xmss.TreeFromKernelKey(job.Key)

	for _, i := range []uint32{0, 1, gpu.MaxXMSSNodes / 2, gpu.MaxXMSSNodes - 1} {
		want, err := tree.Node(xmss.CacheLevel, job.First+i)
		require.NoError(t, err)
		require.Equal(t, want, got.Nodes[i], "node %d", i)
	}
}
