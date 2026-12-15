//go:build (linux || windows || darwin) && (amd64 || arm64)

package opencl

import (
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// envRequire turns "no opencl device" from a skipped test into a failed one. The CI job
// that runs the tests on pocl sets it, so that a broken setup is not a silent pass.
const envRequire = "ETH2_VAL_TOOLS_REQUIRE_OPENCL"

// missingOpenCL ends a test that needs a device on a machine without one.
func missingOpenCL(t *testing.T, format string, args ...any) {
	t.Helper()

	if envEnabled(os.Getenv(envRequire)) {
		t.Fatalf(format+" ("+envRequire+" is set)", args...)
	}

	t.Skipf(format, args...)
}

// testLogger returns a logger that keeps its debug lines for the test to read.
func testLogger() (logrus.FieldLogger, *logtest.Hook) {
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)

	return logger, hook
}

// logged counts the lines with the given message.
func logged(hook *logtest.Hook, message string) int {
	count := 0

	for _, entry := range hook.AllEntries() {
		if entry.Message == message {
			count++
		}
	}

	return count
}

// testDevices lists the devices with a program cache in cacheDir, and skips the test
// when there is none.
func testDevices(t *testing.T, log logrus.FieldLogger, cacheDir string) []*device {
	t.Helper()

	provider := newProvider(log, cacheDir)
	if err := provider.Available(); err != nil {
		missingOpenCL(t, "opencl is not available: %v", err)
	}

	listed, err := provider.Devices(t.Context())
	require.NoError(t, err)

	if len(listed) == 0 {
		missingOpenCL(t, "no opencl device")
	}

	devices := make([]*device, 0, len(listed))

	for _, entry := range listed {
		typed, ok := entry.(*device)
		require.True(t, ok)

		devices = append(devices, typed)
	}

	return devices
}

// forEachDevice runs test once per device, each with its own empty cache directory.
func forEachDevice(
	t *testing.T, test func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook),
) {
	t.Helper()

	log, _ := testLogger()

	for index, listed := range testDevices(t, log, t.TempDir()) {
		t.Run(listed.Info().ID(), func(t *testing.T) {
			log, hook := testLogger()
			dev := testDevices(t, log, t.TempDir())[index]

			test(t, dev, log, hook)
		})
	}
}

// openWorker opens dev and closes the worker at the end of the test.
func openWorker(
	t *testing.T, dev gpu.Device, log logrus.FieldLogger, subtreeHeight int,
) *worker {
	t.Helper()

	opened, err := dev.Open(t.Context(), log, gpu.Options{SubtreeHeight: subtreeHeight})
	require.NoError(t, err)

	typed, ok := opened.(*worker)
	require.True(t, ok)

	t.Cleanup(func() {
		require.NoError(t, typed.Close())
	})

	return typed
}

func testSeed(name string) [32]byte {
	return sha256.Sum256([]byte("eth2-val-tools opencl test seed " + name))
}

// requireReference hashes count nodes of the layer at height, from the node first on, on
// w and compares the result with the reference worker's.
func requireReference(
	t *testing.T, w gpu.Worker, seed [32]byte, height int, first uint64, count int,
) {
	t.Helper()

	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Height: height, First: first, Count: count}

	want, err := gputest.NewReferenceWorker(w.Info(), w.SubtreeHeight()).HashTree(t.Context(), job)
	require.NoError(t, err)

	got, err := w.HashTree(t.Context(), job)
	require.NoError(t, err)
	require.Equal(t, want, got)
}

func TestEnvEnabled(t *testing.T) {
	tests := []struct {
		value string
		want  bool
	}{
		{"", false},
		{"0", false},
		{"false", false},
		{"FALSE", false},
		{"no", false},
		{"off", false},
		{"  ", false},
		{"1", true},
		{"true", true},
		{"yes", true},
		{" 1 ", true},
	}

	for _, test := range tests {
		t.Run(fmt.Sprintf("%q", test.value), func(t *testing.T) {
			require.Equal(t, test.want, envEnabled(test.value))
		})
	}
}

func TestDarwinEnabled(t *testing.T) {
	env := func(values map[string]string) func(string) string {
		return func(name string) string {
			return values[name]
		}
	}

	tests := []struct {
		name string
		goos string
		env  map[string]string
		want bool
	}{
		{"linux", "linux", nil, true},
		{"windows", "windows", nil, true},
		{"linux ignores the variable", "linux", map[string]string{EnvDarwin: "0"}, true},
		{"darwin is off", "darwin", nil, false},
		{"darwin with 0", "darwin", map[string]string{EnvDarwin: "0"}, false},
		{"darwin with another variable", "darwin", map[string]string{EnvCPU: "1"}, false},
		{"darwin opted in", "darwin", map[string]string{EnvDarwin: "1"}, true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.want, darwinEnabled(test.goos, env(test.env)))
		})
	}
}

func TestDeviceTypes(t *testing.T) {
	env := func(value string) func(string) string {
		return func(name string) string {
			if name == EnvCPU {
				return value
			}

			return "1"
		}
	}

	require.Equal(t, clDeviceTypeGPU, deviceTypes(env("")))
	require.Equal(t, clDeviceTypeGPU, deviceTypes(env("0")))
	require.Equal(t, clDeviceTypeGPU|clDeviceTypeCPU, deviceTypes(env("1")))
}

func TestProvider(t *testing.T) {
	log, _ := testLogger()

	require.Equal(t, gpu.BackendOpenCL, NewProvider(log).Backend())

	devices := testDevices(t, log, t.TempDir())
	again := testDevices(t, log, t.TempDir())

	require.Len(t, again, len(devices))

	for index, dev := range devices {
		info := dev.Info()

		require.Equal(t, gpu.BackendOpenCL, info.Backend)
		require.Equal(t, index, info.Index)
		require.Equal(t, fmt.Sprintf("opencl:%d", index), info.ID())
		require.NotEmpty(t, info.Name)
		require.NotEmpty(t, info.Vendor)
		require.NotZero(t, info.Memory)
		require.NotZero(t, dev.maxAlloc)
		require.LessOrEqual(t, dev.maxAlloc, info.Memory)
		require.NotEmpty(t, dev.platform)
		require.Positive(t, dev.localSize)
		require.LessOrEqual(t, dev.localSize, uintptr(maxLocalSize))
		require.NotNil(t, dev.cache)

		// The list is the same on every call.
		require.Equal(t, info, again[index].Info())
		require.Equal(t, dev.id, again[index].id)

		t.Logf("%s: %s (%s), platform %s, driver %s, %s, %d MiB, %d MiB per allocation",
			info.ID(), info.Name, info.Vendor, dev.platform, dev.driverVersion,
			dev.deviceVersion, info.Memory/mebibyte, dev.maxAlloc/mebibyte)
	}

	t.Run("cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		listed, err := newProvider(log, t.TempDir()).Devices(ctx)
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, listed)
	})

	t.Run("default cache directory", func(t *testing.T) {
		want, err := cacheDir()
		require.NoError(t, err)

		// Nothing is written here: the cache is only used when a device is opened.
		cache := newProvider(log, "").cache()
		require.NotNil(t, cache)
		require.Equal(t, want, cache.dir)
	})
}

func TestConformance(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
			return dev.Open(t.Context(), log, gpu.Options{SubtreeHeight: subtreeHeight})
		})
	})
}

func TestOpenClose(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		opened, err := dev.Open(t.Context(), log, gpu.Options{})
		require.NoError(t, err)
		require.Equal(t, DefaultSubtreeHeight, opened.SubtreeHeight())
		require.Equal(t, dev.Info(), opened.Info())

		requireReference(t, opened, testSeed("open"), DefaultSubtreeHeight, 3, 2)
		requireReference(t, opened, testSeed("open"), DefaultSubtreeHeight+3, 1, 1)

		require.NoError(t, opened.Close())
		require.NoError(t, opened.Close(), "a second close")

		result, err := opened.HashTree(t.Context(), gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed("open")), Height: DefaultSubtreeHeight, Count: 1,
		})
		require.ErrorIs(t, err, errClosed)
		require.Nil(t, result)

		// A nil logger falls back to the provider's.
		opened, err = dev.Open(t.Context(), nil, gpu.Options{SubtreeHeight: 12})
		require.NoError(t, err)
		require.Equal(t, 12, opened.SubtreeHeight())
		require.NoError(t, opened.Close())
	})
}

func TestOpenRejects(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		for _, height := range []int{gpu.MaxSubtreeHeight + 1, -1, gpu.MinSubtreeHeight - 1, 100} {
			opened, err := dev.Open(t.Context(), log, gpu.Options{SubtreeHeight: height})
			require.EqualError(t, err, fmt.Sprintf(
				"invalid gpu subtree height %d: must be between 10 and 16", height))
			require.Nil(t, opened)
		}

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		opened, err := dev.Open(ctx, log, gpu.Options{})
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, opened)

		// Nothing was built for any of them.
		require.Zero(t, logged(hook, logBuilt))

		entries, err := os.ReadDir(dev.cache.dir)
		require.NoError(t, err)
		require.Empty(t, entries)
	})
}

func TestHashTreeRejects(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, 11)
		prefix := vrf.KernelPrefix(testSeed("rejects"))

		tests := []struct {
			name string
			job  gpu.TreeJob
			want string
		}{
			{"layer below the subtrees", gpu.TreeJob{Height: 10, Count: 1},
				"invalid layer height 10: must be between the subtree height 11 and 32"},
			{"negative height", gpu.TreeJob{Height: -1, Count: 1},
				"invalid layer height -1: must be between the subtree height 11 and 32"},
			{"layer above the tree", gpu.TreeJob{Height: 33, Count: 1},
				"invalid layer height 33: must be between the subtree height 11 and 32"},
			{"no nodes", gpu.TreeJob{Height: 12},
				"invalid nodes: 0 from node 0 on, the layer at height 12 has 1048576"},
			{"nodes past the end of the layer", gpu.TreeJob{Height: 12, First: 1<<20 - 1, Count: 2},
				"invalid nodes: 2 from node 1048575 on, the layer at height 12 has 1048576"},
		}

		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				test.job.Prefix = prefix

				result, err := w.HashTree(t.Context(), test.job)
				require.EqualError(t, err, test.want)
				require.Nil(t, result)
				require.Zero(t, w.nodes, "no buffer is allocated")
			})
		}

		requireReference(t, w, testSeed("rejects"), 12, 0, 2)
	})
}

func TestTreeBufferLimit(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, gpu.MinSubtreeHeight)
		prefix := vrf.KernelPrefix(testSeed("limit"))

		// A buffer of 32512 nodes (2^14 subtrees and the 6 levels above them), 1.24
		// MiB, where 1 MiB is allowed.
		limit := w.maxAlloc
		w.maxAlloc = mebibyte

		result, err := w.HashTree(t.Context(),
			gpu.TreeJob{Prefix: prefix, Height: gpu.MaxSubtreeHeight, Count: 256})
		require.EqualError(t, err, fmt.Sprintf(
			"the tree buffer needs 2 MiB, %s allows 1 MiB per allocation: "+
				"raise the subtree height (--gpu-subtree-height)", dev.info.Name))
		require.Nil(t, result)
		require.Zero(t, w.nodes, "no buffer is allocated")
		require.Zero(t, w.nodesSize)

		// A buffer of exactly the limit is allowed, and one that does not fit leaves
		// the buffer of the job before in place.
		w.maxAlloc = 12 * nodeSize

		requireReference(t, w, testSeed("limit"), 11, 0, 4)

		nodes := w.nodes
		require.NotZero(t, nodes)
		require.Equal(t, uint64(12*nodeSize), w.nodesSize)

		_, err = w.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Height: 11, Count: 8})
		require.ErrorContains(t, err, "raise the subtree height (--gpu-subtree-height)")
		require.Equal(t, nodes, w.nodes)

		w.maxAlloc = limit

		requireReference(t, w, testSeed("limit"), 11, 0, 8)
		require.Equal(t, uint64(24*nodeSize), w.nodesSize)
	})
}

// cacheEntries lists the keys of the entries in dir and fails on any other file.
func cacheEntries(t *testing.T, dir string) []string {
	t.Helper()

	entries, err := os.ReadDir(dir)
	require.NoError(t, err)

	keys := make([]string, 0, len(entries))

	for _, entry := range entries {
		require.True(t, strings.HasSuffix(entry.Name(), cacheSuffix), "stray file %s", entry.Name())

		keys = append(keys, strings.TrimSuffix(entry.Name(), cacheSuffix))
	}

	return keys
}

func TestProgramCache(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		// The first open builds from source and stores the binary.
		first := openWorker(t, dev, log, 10)

		require.Equal(t, 1, logged(hook, logBuilt))
		require.Equal(t, 1, logged(hook, logCacheStored))
		require.Zero(t, logged(hook, logCacheHit))
		require.Zero(t, logged(hook, logCacheRejected))

		keys := cacheEntries(t, dev.cache.dir)
		require.Len(t, keys, 1)
		require.Equal(t, cacheKey(dev.platform, dev.info.Name, dev.info.Vendor, dev.driverVersion,
			dev.deviceVersion, buildOptions, kernel.OpenCLSources()), keys[0])

		stored, err := dev.cache.load(keys[0])
		require.NoError(t, err)
		require.NotEmpty(t, stored)

		// The second open loads it, also on a device listed anew.
		hook.Reset()

		second := openWorker(t, dev, log, 10)

		require.Equal(t, 1, logged(hook, logCacheHit))
		require.Zero(t, logged(hook, logBuilt))
		require.Zero(t, logged(hook, logCacheStored))

		relisted, err := newProvider(log, dev.cache.dir).Devices(t.Context())
		require.NoError(t, err)

		third := openWorker(t, relisted[dev.info.Index], log, 11)

		require.Equal(t, 2, logged(hook, logCacheHit))
		require.Zero(t, logged(hook, logBuilt))
		require.Equal(t, keys, cacheEntries(t, dev.cache.dir))

		// The program from the cache computes what the one from source computes.
		for _, w := range []*worker{first, second, third} {
			requireReference(t, w, testSeed("cache"), 12, 7, 1)
		}
	})
}

func TestProgramCacheCorruptEntry(t *testing.T) {
	garbage := []byte(strings.Repeat("this is not a program binary of any opencl driver ", 64))

	tests := []struct {
		name    string
		corrupt func(t *testing.T, cache *programCache, key string)
	}{
		{"damaged file", func(t *testing.T, cache *programCache, key string) {
			content, err := os.ReadFile(cache.path(key))
			require.NoError(t, err)

			content[len(content)/2] ^= 0xff
			require.NoError(t, os.WriteFile(cache.path(key), content, 0o600))
		}},
		{"truncated file", func(t *testing.T, cache *programCache, key string) {
			content, err := os.ReadFile(cache.path(key))
			require.NoError(t, err)
			require.NoError(t, os.WriteFile(cache.path(key), content[:len(content)/2], 0o600))
		}},
		{"binary the driver rejects", func(t *testing.T, cache *programCache, key string) {
			require.NoError(t, cache.store(key, garbage))
		}},
	}

	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		openWorker(t, dev, log, 10)

		keys := cacheEntries(t, dev.cache.dir)
		require.Len(t, keys, 1)

		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				test.corrupt(t, dev.cache, keys[0])
				hook.Reset()

				w := openWorker(t, dev, log, 10)

				require.Equal(t, 1, logged(hook, logCacheRejected))
				require.Zero(t, logged(hook, logCacheHit))
				require.Equal(t, 1, logged(hook, logBuilt))
				require.Equal(t, 1, logged(hook, logCacheStored))

				requireReference(t, w, testSeed("corrupt"), 12, 7, 1)

				// The entry was replaced by a binary the driver takes.
				require.Equal(t, keys, cacheEntries(t, dev.cache.dir))

				replaced, err := dev.cache.load(keys[0])
				require.NoError(t, err)
				require.NotEqual(t, garbage, replaced)

				hook.Reset()

				again := openWorker(t, dev, log, 10)

				require.Equal(t, 1, logged(hook, logCacheHit))
				require.Zero(t, logged(hook, logBuilt))

				requireReference(t, again, testSeed("corrupt"), 12, 7, 1)
			})
		}
	})
}

func TestProgramCacheUnusable(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		t.Run("no cache", func(t *testing.T) {
			uncached := *dev
			uncached.cache = nil

			w := openWorker(t, &uncached, log, 10)

			require.Equal(t, 1, logged(hook, logBuilt))
			require.Zero(t, logged(hook, logCacheStored))
			requireReference(t, w, testSeed("unusable"), 12, 7, 1)
		})

		t.Run("directory is a file", func(t *testing.T) {
			file := filepath.Join(t.TempDir(), "file")
			require.NoError(t, os.WriteFile(file, []byte("x"), 0o600))

			blocked := *dev
			blocked.cache = &programCache{dir: file}

			hook.Reset()

			w := openWorker(t, &blocked, log, 10)

			require.Equal(t, 1, logged(hook, logBuilt))
			require.Zero(t, logged(hook, logCacheStored))
			require.Equal(t, 1, logged(hook, "failed to cache the opencl program"))
			requireReference(t, w, testSeed("unusable"), 12, 7, 1)
		})

		require.Empty(t, cacheEntries(t, dev.cache.dir))
	})
}

// expiringContext is a context that is cancelled after a number of Err calls: it
// cancels a job at a known point between two launches.
type expiringContext struct {
	context.Context

	checks atomic.Int64
}

func (c *expiringContext) Err() error {
	if c.checks.Add(-1) < 0 {
		return context.Canceled
	}

	return c.Context.Err()
}

func TestCancelBetweenLaunches(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		// A job checks the context once at its start, after each of the subtree
		// launches and once after the reduce launches.
		const checksOfJob = 2 + subtreeParts

		w := openWorker(t, dev, log, gpu.MinSubtreeHeight)
		// Every subtree is a launch of its own: 16 subtrees, 16 launches.
		w.minPart = 1

		job := gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed("cancel")),
			Height: 14,
			First:  3,
			Count:  subtreeParts / 16,
		}

		for checks := range int64(checksOfJob) {
			ctx := &expiringContext{Context: t.Context()}
			ctx.checks.Store(checks)

			result, err := w.HashTree(ctx, job)
			require.ErrorIs(t, err, context.Canceled, "%d checks", checks)
			require.Nil(t, result)
		}

		ctx := &expiringContext{Context: t.Context()}
		ctx.checks.Store(checksOfJob)

		result, err := w.HashTree(ctx, job)
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Equal(t, int64(0), ctx.checks.Load())

		requireReference(t, w, testSeed("cancel"), 14, 3, 1)
	})
}

func TestConcurrentJobs(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, gpu.MinSubtreeHeight)

		type outcome struct {
			job gpu.TreeJob
			got *gpu.TreeResult
			err error
		}

		outcomes := make([]outcome, 12)

		var group sync.WaitGroup

		for i := range outcomes {
			outcomes[i].job = gpu.TreeJob{
				Prefix: vrf.KernelPrefix(testSeed(fmt.Sprintf("concurrent %d", i%3))),
				Height: gpu.MinSubtreeHeight + i%4,
				First:  uint64(50 * i),
				Count:  1 + i%2,
			}

			group.Go(func() {
				outcomes[i].got, outcomes[i].err = w.HashTree(t.Context(), outcomes[i].job)
			})
		}

		group.Wait()

		for _, outcome := range outcomes {
			require.NoError(t, outcome.err)

			want, err := gputest.NewReferenceWorker(w.Info(), w.SubtreeHeight()).HashTree(
				t.Context(), outcome.job)
			require.NoError(t, err)
			require.Equal(t, want, outcome.got)
		}
	})
}

// TestKey hashes a key over a million slots the way the key generator does: with the
// default subtree height, through the device hasher, which verifies the result.
func TestKey(t *testing.T) {
	slots := pq.Range{First: 1 << 24, Last: 1<<24 + 1<<20 - 1}
	seed := testSeed("key")

	want, err := vrf.ComputeKey(t.Context(), seed, slots)
	require.NoError(t, err)

	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		opened, err := dev.Open(t.Context(), log, gpu.Options{})
		require.NoError(t, err)

		hasher := vrf.NewDeviceHasher(opened)

		require.False(t, hasher.UsesCPU())
		require.Equal(t, dev.info.ID()+" ("+dev.info.Name+")", hasher.Name())

		for range 2 {
			key, err := hasher.Key(t.Context(), seed, slots)
			require.NoError(t, err)
			require.Equal(t, want, key)
		}

		// Closing the hasher closes the worker.
		require.NoError(t, hasher.Close())

		_, err = hasher.Key(t.Context(), seed, slots)
		require.ErrorIs(t, err, errClosed)
	})
}

// TestHashXMSS hashes nodes of leanXMSS keys and compares them with the reference
// worker's, which hashes them with the tree of the xmss package.
func TestHashXMSS(t *testing.T) {
	tests := []struct {
		name   string
		leaves pq.Range
		first  uint32
		count  int
	}{
		{"first node", pq.FullRange, 0, 1},
		{"nodes in the middle of the tree", pq.FullRange, 0x2a5c37, 3},
		{"last nodes of the tree", pq.FullRange, 1<<22 - 2, 2},
		{"pruned key", pq.Range{First: 5000, Last: 1 << 20}, 5, 4},
		{"the same buffer again", pq.Range{First: 5000, Last: 1 << 20}, 100, 4},
	}

	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, gpu.MinSubtreeHeight)
		reference := gputest.NewReferenceWorker(w.Info(), w.SubtreeHeight())

		for _, test := range tests {
			tree, err := xmss.NewTree(testSeed("xmss "+test.name), test.leaves)
			require.NoError(t, err)

			job := gpu.XMSSJob{Key: tree.KernelKey(), First: test.first, Count: test.count}

			want, err := reference.HashXMSS(t.Context(), job)
			require.NoError(t, err)

			got, err := w.HashXMSS(t.Context(), job)
			require.NoError(t, err, test.name)
			require.Equal(t, want, got, test.name)
		}

		for _, job := range []gpu.XMSSJob{
			{}, {Count: -1}, {Count: gpu.MaxXMSSNodes + 1}, {First: 1 << 22, Count: 1},
			{First: 1<<22 - 1, Count: 2},
		} {
			result, err := w.HashXMSS(t.Context(), job)
			require.ErrorContains(t, err, "leanXMSS nodes")
			require.Nil(t, result)
		}

		// A buffer that is larger than the device allows.
		limit := w.maxAlloc
		w.maxAlloc = 1024

		_, err := w.HashXMSS(t.Context(), gpu.XMSSJob{Count: 1})
		require.EqualError(t, err, fmt.Sprintf(
			"the leanXMSS node buffer needs 1 MiB, %s allows 0 MiB per allocation", dev.info.Name))

		w.maxAlloc = limit

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		result, err := w.HashXMSS(ctx, gpu.XMSSJob{Count: 1})
		require.ErrorIs(t, err, context.Canceled)
		require.Nil(t, result)

		// Trees and leanXMSS keys are hashed by one worker in turn.
		requireReference(t, w, testSeed("after xmss"), 11, 3, 2)

		require.NoError(t, w.Close())

		_, err = w.HashXMSS(t.Context(), gpu.XMSSJob{Count: 1})
		require.ErrorIs(t, err, errClosed)
	})
}
