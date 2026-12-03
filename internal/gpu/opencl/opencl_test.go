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
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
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

// requireReference hashes one tree on w and compares the result with the reference
// worker's.
func requireReference(t *testing.T, w gpu.Worker, seed [32]byte, depth int) {
	t.Helper()

	job := gpu.TreeJob{Prefix: vrf.KernelPrefix(seed), Depth: depth}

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

		requireReference(t, opened, testSeed("open"), DefaultSubtreeHeight)
		requireReference(t, opened, testSeed("open"), DefaultSubtreeHeight+3)

		require.NoError(t, opened.Close())
		require.NoError(t, opened.Close(), "a second close")

		result, err := opened.HashTree(t.Context(), gpu.TreeJob{
			Prefix: vrf.KernelPrefix(testSeed("open")), Depth: DefaultSubtreeHeight,
		})
		require.ErrorIs(t, err, errClosed)
		require.Nil(t, result)

		// A nil logger falls back to the provider's.
		opened, err = dev.Open(t.Context(), nil, gpu.Options{SubtreeHeight: 3})
		require.NoError(t, err)
		require.Equal(t, 3, opened.SubtreeHeight())
		require.NoError(t, opened.Close())
	})
}

func TestOpenRejects(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		for _, height := range []int{gpu.MaxSubtreeHeight + 1, -1, 100} {
			opened, err := dev.Open(t.Context(), log, gpu.Options{SubtreeHeight: height})
			require.EqualError(t, err, fmt.Sprintf(
				"invalid gpu subtree height %d: must be between 1 and 16", height))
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
		w := openWorker(t, dev, log, 4)
		prefix := vrf.KernelPrefix(testSeed("rejects"))

		tests := []struct {
			name  string
			depth int
			want  string
		}{
			{"depth below the subtree height", 3,
				"invalid gpu subtree height 4: must be between 1 and 3"},
			{"depth 0", 0, "invalid tree depth 0"},
			{"negative depth", -1, "invalid tree depth -1"},
			{"more levels than the kernels address", 36,
				"a tree of depth 36 needs a subtree height of at least 5"},
		}

		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				result, err := w.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: test.depth})
				require.EqualError(t, err, test.want)
				require.Nil(t, result)
				require.Zero(t, w.nodes, "no buffer is allocated")
			})
		}

		requireReference(t, w, testSeed("rejects"), 6)
	})
}

func TestTreeBufferLimit(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, 1)
		prefix := vrf.KernelPrefix(testSeed("limit"))

		t.Run("device limit", func(t *testing.T) {
			// Depth 31 with a subtree height of 1: 2^30 subtrees, 64 GiB of nodes.
			const needed = 64 << 30

			if dev.maxAlloc == 0 || dev.maxAlloc >= needed {
				t.Skipf("%s allows %d MiB per allocation", dev.info.Name, dev.maxAlloc/mebibyte)
			}

			result, err := w.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: vrf.TreeDepth})
			require.EqualError(t, err, fmt.Sprintf(
				"the tree buffer needs 65536 MiB, %s allows %d MiB per allocation: "+
					"raise the subtree height (--gpu-subtree-height)", dev.info.Name, dev.maxAlloc/mebibyte))
			require.Nil(t, result)
			require.Zero(t, w.nodes, "no buffer is allocated")
			require.Zero(t, w.nodesSize)
		})

		t.Run("lowered limit", func(t *testing.T) {
			// The same check against a limit every device is above: a 4 MiB buffer
			// (depth 17, 2^16 subtrees) where 3 MiB are allowed.
			limit := w.maxAlloc
			w.maxAlloc = 3 * mebibyte

			result, err := w.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: 17})
			require.EqualError(t, err, fmt.Sprintf(
				"the tree buffer needs 4 MiB, %s allows 3 MiB per allocation: "+
					"raise the subtree height (--gpu-subtree-height)", dev.info.Name))
			require.Nil(t, result)
			require.Zero(t, w.nodes, "no buffer is allocated")

			// A buffer of exactly the limit is allowed, and one that does not fit
			// leaves the buffer of the job before in place.
			w.maxAlloc = 2 * 64 * nodeSize

			requireReference(t, w, testSeed("limit"), 7)

			nodes := w.nodes
			require.NotZero(t, nodes)
			require.Equal(t, uint64(2*64*nodeSize), w.nodesSize)

			_, err = w.HashTree(t.Context(), gpu.TreeJob{Prefix: prefix, Depth: 8})
			require.ErrorContains(t, err, "raise the subtree height (--gpu-subtree-height)")
			require.Equal(t, nodes, w.nodes)

			w.maxAlloc = limit

			requireReference(t, w, testSeed("limit"), 8)
			require.Equal(t, uint64(2*128*nodeSize), w.nodesSize)
		})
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
		first := openWorker(t, dev, log, 4)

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

		second := openWorker(t, dev, log, 4)

		require.Equal(t, 1, logged(hook, logCacheHit))
		require.Zero(t, logged(hook, logBuilt))
		require.Zero(t, logged(hook, logCacheStored))

		relisted, err := newProvider(log, dev.cache.dir).Devices(t.Context())
		require.NoError(t, err)

		third := openWorker(t, relisted[dev.info.Index], log, 5)

		require.Equal(t, 2, logged(hook, logCacheHit))
		require.Zero(t, logged(hook, logBuilt))
		require.Equal(t, keys, cacheEntries(t, dev.cache.dir))

		// The program from the cache computes what the one from source computes.
		for _, w := range []*worker{first, second, third} {
			requireReference(t, w, testSeed("cache"), 9)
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
		openWorker(t, dev, log, 4)

		keys := cacheEntries(t, dev.cache.dir)
		require.Len(t, keys, 1)

		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				test.corrupt(t, dev.cache, keys[0])
				hook.Reset()

				w := openWorker(t, dev, log, 4)

				require.Equal(t, 1, logged(hook, logCacheRejected))
				require.Zero(t, logged(hook, logCacheHit))
				require.Equal(t, 1, logged(hook, logBuilt))
				require.Equal(t, 1, logged(hook, logCacheStored))

				requireReference(t, w, testSeed("corrupt"), 9)

				// The entry was replaced by a binary the driver takes.
				require.Equal(t, keys, cacheEntries(t, dev.cache.dir))

				replaced, err := dev.cache.load(keys[0])
				require.NoError(t, err)
				require.NotEqual(t, garbage, replaced)

				hook.Reset()

				again := openWorker(t, dev, log, 4)

				require.Equal(t, 1, logged(hook, logCacheHit))
				require.Zero(t, logged(hook, logBuilt))

				requireReference(t, again, testSeed("corrupt"), 6)
			})
		}
	})
}

func TestProgramCacheUnusable(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, hook *logtest.Hook) {
		t.Run("no cache", func(t *testing.T) {
			uncached := *dev
			uncached.cache = nil

			w := openWorker(t, &uncached, log, 4)

			require.Equal(t, 1, logged(hook, logBuilt))
			require.Zero(t, logged(hook, logCacheStored))
			requireReference(t, w, testSeed("unusable"), 6)
		})

		t.Run("directory is a file", func(t *testing.T) {
			file := filepath.Join(t.TempDir(), "file")
			require.NoError(t, os.WriteFile(file, []byte("x"), 0o600))

			blocked := *dev
			blocked.cache = &programCache{dir: file}

			hook.Reset()

			w := openWorker(t, &blocked, log, 4)

			require.Equal(t, 1, logged(hook, logBuilt))
			require.Zero(t, logged(hook, logCacheStored))
			require.Equal(t, 1, logged(hook, "failed to cache the opencl program"))
			requireReference(t, w, testSeed("unusable"), 6)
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
		w := openWorker(t, dev, log, 4)
		job := gpu.TreeJob{Prefix: vrf.KernelPrefix(testSeed("cancel")), Depth: 12}

		// A job checks the context once at its start, after each of the 8 subtree
		// launches and once after the reduce launches: 10 checks.
		for checks := range int64(10) {
			ctx := &expiringContext{Context: t.Context()}
			ctx.checks.Store(checks)

			result, err := w.HashTree(ctx, job)
			require.ErrorIs(t, err, context.Canceled, "%d checks", checks)
			require.Nil(t, result)
		}

		ctx := &expiringContext{Context: t.Context()}
		ctx.checks.Store(10)

		result, err := w.HashTree(ctx, job)
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Equal(t, int64(0), ctx.checks.Load())

		requireReference(t, w, testSeed("cancel"), 12)
	})
}

func TestConcurrentJobs(t *testing.T) {
	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		w := openWorker(t, dev, log, 3)

		type outcome struct {
			depth int
			seed  [32]byte
			got   *gpu.TreeResult
			err   error
		}

		outcomes := make([]outcome, 12)

		var group sync.WaitGroup

		for i := range outcomes {
			outcomes[i].depth = 5 + i%4
			outcomes[i].seed = testSeed(fmt.Sprintf("concurrent %d", i%3))

			group.Go(func() {
				outcomes[i].got, outcomes[i].err = w.HashTree(t.Context(), gpu.TreeJob{
					Prefix: vrf.KernelPrefix(outcomes[i].seed), Depth: outcomes[i].depth,
				})
			})
		}

		group.Wait()

		for _, outcome := range outcomes {
			require.NoError(t, outcome.err)

			want, err := gputest.NewReferenceWorker(w.Info(), w.SubtreeHeight()).HashTree(
				t.Context(), gpu.TreeJob{
					Prefix: vrf.KernelPrefix(outcome.seed), Depth: outcome.depth,
				})
			require.NoError(t, err)
			require.Equal(t, want, outcome.got)
		}
	})
}

// TestDepth20 hashes a tree of a million leaves the way the key generator does: with the
// default subtree height, through the device hasher, which verifies the result.
func TestDepth20(t *testing.T) {
	const depth = 20

	seed := testSeed("depth 20")

	want, err := vrf.ComputeState(t.Context(), seed, depth)
	require.NoError(t, err)

	forEachDevice(t, func(t *testing.T, dev *device, log logrus.FieldLogger, _ *logtest.Hook) {
		opened, err := dev.Open(t.Context(), log, gpu.Options{})
		require.NoError(t, err)

		hasher := vrf.NewDeviceHasher(opened)

		require.False(t, hasher.UsesCPU())
		require.Equal(t, dev.info.ID()+" ("+dev.info.Name+")", hasher.Name())

		for range 2 {
			state, err := hasher.TreeState(t.Context(), seed, depth)
			require.NoError(t, err)
			require.Equal(t, want, state)
		}

		// Closing the hasher closes the worker.
		require.NoError(t, hasher.Close())

		_, err = hasher.TreeState(t.Context(), seed, depth)
		require.ErrorIs(t, err, errClosed)
	})
}
