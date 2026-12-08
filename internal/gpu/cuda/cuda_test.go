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
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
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

// requireState hashes the tree of seed on worker, through the verifying device hasher,
// and compares the tree state with the one the CPU computes.
func requireState(t *testing.T, worker gpu.Worker, seed [32]byte, depth int) {
	t.Helper()

	// The hasher is not closed: that would close the worker.
	got, err := vrf.NewDeviceHasher(worker).TreeState(t.Context(), seed, depth)
	require.NoError(t, err)

	want, err := vrf.ComputeState(t.Context(), seed, depth)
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

			requireState(t, worker, testSeed("every device"), 10)
			require.NoError(t, worker.Close())
		})
	}
}

func TestOpenRejects(t *testing.T) {
	device := requireDevices(t)[0]

	for _, height := range []int{-1, gpu.MaxSubtreeHeight + 1, 64} {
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

		// One kernel thread hashes the whole tree and the reduce kernel does not run.
		// The device hasher hashes the first subtree again on the CPU, here the tree.
		state, err := vrf.NewDeviceHasher(worker).TreeState(
			t.Context(), testSeed("highest"), gpu.MaxSubtreeHeight)
		require.NoError(t, err)
		require.Len(t, state.Siblings, gpu.MaxSubtreeHeight)
		require.NoError(t, worker.Close())
	})
}

func TestHashTreeRejects(t *testing.T) {
	const subtreeHeight = 1

	worker := openWorker(t, subtreeHeight)
	prefix := vrf.KernelPrefix(testSeed("rejects"))

	t.Run("tree buffer larger than the device memory", func(t *testing.T) {
		// 2^30 subtrees need two buffers of 32 GiB: 65536 MiB.
		const depth, needMiB = 31, 65536

		info := worker.Info()
		if info.Memory/mebibyte >= needMiB {
			t.Skipf("%s has %d MiB: the tree buffer fits", info.Name, info.Memory/mebibyte)
		}

		result, err := worker.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: depth})
		require.EqualError(t, err, fmt.Sprintf(
			"the tree buffer needs %d MiB of gpu memory, %s has %d MiB: raise the subtree height (--gpu-subtree-height)",
			needMiB, info.Name, info.Memory/mebibyte))
		require.Nil(t, result)
	})

	tests := []struct {
		name  string
		depth int
		want  string
	}{
		{"depth below the subtree height", 0, "invalid tree depth 0"},
		{"negative depth", -3, "invalid tree depth -3"},
		{"more subtrees than the kernel counts", 33, "invalid tree depth 33"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result, err := worker.HashTree(t.Context(),
				gpu.TreeJob{Prefix: prefix, Depth: test.depth})
			require.ErrorContains(t, err, test.want)
			require.Nil(t, result)
		})
	}

	t.Run("subtree height above the depth", func(t *testing.T) {
		deep := openWorker(t, 8)

		result, err := deep.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: 7})
		require.ErrorContains(t, err, "invalid gpu subtree height 8")
		require.Nil(t, result)
	})

	// The worker hashes on after every rejected job.
	requireState(t, worker, testSeed("rejects"), 9)
}

func TestDefaultSubtreeHeight(t *testing.T) {
	worker := openWorker(t, 0)
	require.Equal(t, DefaultSubtreeHeight, worker.SubtreeHeight())

	// Depths in falling and rising order: the node buffer is reallocated every time
	// but the last, which has the size of the one before.
	for _, depth := range []int{20, DefaultSubtreeHeight, 13, 13} {
		t.Run(fmt.Sprintf("depth %d", depth), func(t *testing.T) {
			requireState(t, worker, testSeed("default height"), depth)
		})
	}
}

func TestSubtreePaths(t *testing.T) {
	// Exercise every subtree and reduction kernel path against the CPU reference:
	// - subh 1..6 with depth >= subh + 5 hits 8T-MC (subtree_8t_megachunk +
	//   reduce_8t_bitsliced + reduce_8t_bitsliced_final) on Volta+ GPUs with enough
	//   opt-in shared memory, covering r_lvl == 0, single-warp final, multi-pass
	//   bit-sliced reduction, and multi-part base_m != 0;
	// - subh 7..8 with subtrees >= 256 (count/part >= 32, base != 0) hits subtree_16t (16T-r2);
	// - small trees (depth < subh + 5, count/part < 32) hit subtree_1 / subtree_smem;
	// - subh > 8 hits the generic subtree fallback.
	cases := []struct {
		name  string
		subh  int
		depth int
	}{
		{"subh1_small", 1, 5},
		{"subh1_mc_top5_rlvl0", 1, 6},
		{"subh1_mc_top6_rlvl1", 1, 7},
		{"subh1_mc_top8_base", 1, 9},
		{"subh2_mc_top10_rlvl5", 2, 12},
		{"subh2_mc_top11_multipass", 2, 13},
		{"subh3_mc_top12_multipass", 3, 15},
		{"subh4_mc_top8_base", 4, 12},
		{"subh5_mc_top8_base", 5, 13},
		{"subh6_small_smem", 6, 9},
		{"subh6_mc_top5_rlvl0", 6, 11},
		{"subh6_mc_top8_base", 6, 14},
		{"subh6_mc_top11_multipass", 6, 17},
		{"subh7_16t_32perpart", 7, 15},
		{"subh8_16t_32perpart", 8, 16},
		{"subh9_generic", 9, 13},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			worker := openWorker(t, tc.subh)
			requireState(t, worker, testSeed("subtree paths "+tc.name), tc.depth)
		})
	}

	// Verify arbitrary non-zero bits across all 7 prefix lanes (including upper pre[5]/pre[6])
	// by comparing 8T-MC (subh=6, multi-part & multi-pass) and 16T-r2 (subh=7, 8 parts x 32)
	// against the generic fallback kernel (subh=9) on the same tree root and shared upper siblings.
	t.Run("arbitrary_prefix_bitsliced", func(t *testing.T) {
		prefix := [7]uint64{
			0x0123456789abcdef, 0xfedcba9876543210, 0x1122334455667788,
			0x99aabbccddeeff00, 0xdeadbeefcafebabe, 0xa5a5a5a55a5a5a5a,
			0x0f0f0f0ff0f0f0f0,
		}
		job := gpu.TreeJob{Prefix: prefix, Depth: 15}

		got8tMC, err := openWorker(t, 6).HashTree(t.Context(), job)
		require.NoError(t, err)

		got16t, err := openWorker(t, 7).HashTree(t.Context(), job)
		require.NoError(t, err)

		gotGeneric, err := openWorker(t, 9).HashTree(t.Context(), job)
		require.NoError(t, err)

		require.Equal(t, gotGeneric.Root, got8tMC.Root)
		require.Equal(t, gotGeneric.Root, got16t.Root)
		// Siblings at levels 9..14 (indices 3..8 for subh=6, 2..7 for subh=7, 0..5 for subh=9)
		// must match bit-for-bit across all three kernel tiers.
		require.Equal(t, gotGeneric.Siblings, got8tMC.Siblings[3:])
		require.Equal(t, gotGeneric.Siblings, got16t.Siblings[2:])

		// Also check multi-pass 8T-MC (top=11 -> 5 + 1 bit-sliced passes + top-5) on arbitrary prefix.
		deepJob := gpu.TreeJob{Prefix: prefix, Depth: 17}
		gotDeepMC, err := openWorker(t, 6).HashTree(t.Context(), deepJob)
		require.NoError(t, err)

		gotDeepGeneric, err := openWorker(t, 9).HashTree(t.Context(), deepJob)
		require.NoError(t, err)
		require.Equal(t, gotDeepGeneric.Root, gotDeepMC.Root)
		require.Equal(t, gotDeepGeneric.Siblings, gotDeepMC.Siblings[3:])
	})
}

func TestTwoWorkersOnOneDevice(t *testing.T) {
	const (
		depth  = 14
		rounds = 3
	)

	workers := []gpu.Worker{openWorker(t, 5), openWorker(t, 7)}

	type outcome struct {
		state vrf.State
		err   error
	}

	outcomes := make([][]outcome, len(workers))

	var wg sync.WaitGroup

	for i, worker := range workers {
		outcomes[i] = make([]outcome, rounds)

		wg.Go(func() {
			hasher := vrf.NewDeviceHasher(worker)

			for round := range rounds {
				seed := testSeed(fmt.Sprintf("two workers %d", round))
				state, err := hasher.TreeState(t.Context(), seed, depth)
				outcomes[i][round] = outcome{state: state, err: err}
			}
		})
	}

	wg.Wait()

	for round := range rounds {
		want, err := vrf.ComputeState(t.Context(), testSeed(fmt.Sprintf("two workers %d", round)), depth)
		require.NoError(t, err)

		for i := range workers {
			require.NoError(t, outcomes[i][round].err)
			require.Equal(t, want, outcomes[i][round].state, "worker %d round %d", i, round)
		}
	}
}

func TestConcurrentHashTree(t *testing.T) {
	const callers = 8

	worker := openWorker(t, 4)
	depths := []int{9, 12, 6, 11}

	results := make([]*gpu.TreeResult, callers)
	errs := make([]error, callers)

	var wg sync.WaitGroup

	for i := range callers {
		wg.Go(func() {
			job := gpu.TreeJob{
				Prefix: vrf.KernelPrefix(testSeed(fmt.Sprintf("concurrent %d", i))),
				Depth:  depths[i%len(depths)],
			}
			results[i], errs[i] = worker.HashTree(t.Context(), job)
		})
	}

	wg.Wait()

	reference := gputest.NewReferenceWorker(worker.Info(), worker.SubtreeHeight())

	for i := range callers {
		require.NoError(t, errs[i])

		want, err := reference.HashTree(t.Context(), gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed(fmt.Sprintf("concurrent %d", i))),
			Depth:  depths[i%len(depths)],
		})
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
	worker := openWorker(t, 4)
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed("between launches")), Depth: 12}

	// Err is asked once by HashTree, once at the start of the job on the worker thread
	// and once before each of the 8 subtree launches. The job is stopped before every
	// launch in turn; with 10 answers it runs to its end.
	for calls := int32(1); calls <= 10; calls++ {
		t.Run(fmt.Sprintf("%d calls", calls), func(t *testing.T) {
			ctx := &expiringContext{Context: t.Context()}
			ctx.calls.Store(calls)

			result, err := worker.HashTree(ctx, job)

			if calls == 10 {
				require.NoError(t, err)
				require.NotNil(t, result)

				return
			}

			require.ErrorIs(t, err, context.Canceled)
			require.Nil(t, result)

			// The stopped job left part of level 0 unwritten: the next one is complete.
			requireState(t, worker, testSeed("between launches"), 12)
		})
	}
}

func TestCancelDuringJob(t *testing.T) {
	const depth = 24

	worker := openWorker(t, 0)
	prefix := vrf.KernelPrefix(testSeed("cancel during job"))

	// The job is cancelled at different points of its run. Whether a call still
	// finishes depends on the speed of the device: both outcomes are valid, a third
	// one is not.
	for _, after := range []time.Duration{0, 200 * time.Microsecond, 2 * time.Millisecond} {
		t.Run(after.String(), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			timer := time.AfterFunc(after, cancel)

			defer timer.Stop()
			defer cancel()

			result, err := worker.HashTree(ctx, gpu.TreeJob{Prefix: prefix, Depth: depth})
			if err != nil {
				require.ErrorIs(t, err, context.Canceled)
				require.Nil(t, result)

				return
			}

			require.Len(t, result.Siblings, depth-worker.SubtreeHeight())
		})
	}

	// The worker stopped the cancelled jobs and hashes correctly afterwards.
	requireState(t, worker, testSeed("after cancel"), 12)
}

func TestClose(t *testing.T) {
	device := requireDevices(t)[0]
	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed("close")), Depth: 12}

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

					if len(result.Siblings) != job.Depth-worker.SubtreeHeight() {
						failures <- fmt.Errorf("got %d siblings", len(result.Siblings))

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
