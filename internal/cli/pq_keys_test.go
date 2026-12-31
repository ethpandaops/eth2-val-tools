package cli

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sirupsen/logrus"
	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const (
	// testXMSSLeaves is the --xmss-leaves of the pq-keys tests: keys built in no time.
	testXMSSLeaves = "0:15"
	// testVRFSlots is the --vrf-slots of the pq-keys tests: the smallest range whose
	// cached layer is as high as the subtrees of a GPU, so that a GPU hashes 256 of
	// its nodes and the CPU the last one.
	testVRFSlots = "0:262144"
	// testChainID is the --chain-id of the pq-keys tests.
	testChainID = 560048
)

// The ranges of testXMSSLeaves and testVRFSlots.
var (
	testLeaves = pq.Range{First: 0, Last: 15}
	testSlots  = pq.Range{First: 0, Last: 1 << 18}
)

// deviceCounts counts what the commands do with the devices that share it.
type deviceCounts struct {
	// opened is the number of workers opened, closed the number of Close calls.
	opened atomic.Int64
	closed atomic.Int64
	// closedAgain is the number of Close calls on a worker that was closed before.
	closedAgain atomic.Int64
	// trees is the number of VRF jobs hashed: one per VRF key.
	trees atomic.Int64
	// xmssJobs is the number of leanXMSS jobs hashed.
	xmssJobs atomic.Int64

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
	// beforeTree, if set, is called before every job is hashed.
	beforeTree func()
	// corruptNode makes the workers return a wrong first node, as a faulty GPU would.
	corruptNode bool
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

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	result, err := w.Worker.HashTree(ctx, job)
	if err != nil {
		return nil, err
	}

	w.device.counts.trees.Add(1)

	if w.device.corruptNode {
		result.Nodes[0][0] ^= 1
	}

	return result, nil
}

func (w *countingWorker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	result, err := w.Worker.HashXMSS(ctx, job)
	if err != nil {
		return nil, err
	}

	w.device.counts.xmssJobs.Add(1)

	if w.device.corruptNode {
		result.Nodes[0][0] ^= 1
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

// pqKeysArgs are the arguments of a pq-keys run that writes keys over small ranges to
// out.
func pqKeysArgs(out string, extra ...string) []string {
	return append([]string{
		"pq-keys", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID),
		"--xmss-leaves", testXMSSLeaves, "--vrf-slots", testVRFSlots, "--out-loc", out,
	}, extra...)
}

// pqKeysBase is the path without extension of the key files of the test mnemonic.
func pqKeysBase(t *testing.T, out string, role erc8517.Role) string {
	t.Helper()

	seed, err := mnemonic.Seed(testMnemonic, "")
	require.NoError(t, err)

	return filepath.Join(out, keygen.FileBase(seed, testChainID, role, 0))
}

func requireFile(t *testing.T, path string) []byte {
	t.Helper()

	data, err := os.ReadFile(path)
	require.NoError(t, err)

	return data
}

// pqKeysFixture is a machine without Metal, with two CUDA GPUs and one OpenCL GPU.
type pqKeysFixture struct {
	cudaCounts   *deviceCounts
	openclCounts *deviceCounts
	cuda         []*countingDevice
	opencl       *countingDevice
	providers    []gpu.Provider
}

func newPQKeysFixture() *pqKeysFixture {
	f := &pqKeysFixture{cudaCounts: &deviceCounts{}, openclCounts: &deviceCounts{}}

	f.cuda = []*countingDevice{
		newCountingDevice(f.cudaCounts,
			gpu.Info{Backend: gpu.BackendCUDA, Index: 0, Name: "reference a", Vendor: "NVIDIA"}),
		newCountingDevice(f.cudaCounts,
			gpu.Info{Backend: gpu.BackendCUDA, Index: 1, Name: "reference b", Vendor: "NVIDIA"}),
	}
	f.opencl = newCountingDevice(f.openclCounts,
		gpu.Info{Backend: gpu.BackendOpenCL, Index: 0, Name: "reference c", Vendor: "Other"})

	f.providers = []gpu.Provider{
		gputest.NewReferenceProvider(gpu.BackendMetal, errors.New("no metal driver")),
		gputest.NewReferenceProvider(gpu.BackendCUDA, nil, f.cuda[0], f.cuda[1]),
		gputest.NewReferenceProvider(gpu.BackendOpenCL, nil, f.opencl),
	}

	return f
}

// noGPUProviders is a machine on which no backend can be used.
func noGPUProviders() []gpu.Provider {
	return []gpu.Provider{
		gputest.NewReferenceProvider(gpu.BackendMetal, errors.New("no metal driver")),
		gputest.NewReferenceProvider(gpu.BackendCUDA, errors.New("no cuda driver")),
		gputest.NewReferenceProvider(gpu.BackendOpenCL, errors.New("no opencl driver")),
	}
}

func requireLeanXMSS(t *testing.T) {
	t.Helper()

	if !xmss.Supported {
		t.Skip("this build has no leanXMSS support")
	}
}

// TestPQKeysCommand generates the keys of the same accounts on reference GPUs, with
// --gpu off and on a machine without GPU, and compares the files.
func TestPQKeysCommand(t *testing.T) {
	requireLeanXMSS(t)

	const (
		gpuHashing = `msg="hashing VRF keys on the gpu (cuda:0 (reference a), cuda:1 (reference b))"`
		cpuHashing = `msg="hashing VRF keys on the cpu: no gpu in use"`
	)

	stateSize := 40 + vrf.CacheSize(testSlots)

	// Two accounts on the two GPUs --gpu auto selects: every other run is compared
	// with the files of this one.
	f := newPQKeysFixture()
	gpuOut := filepath.Join(t.TempDir(), "out")
	gpuBase := pqKeysBase(t, gpuOut, erc8517.RoleValidator)

	res := runWithProviders(t.Context(), f.providers, pqKeysArgs(gpuOut,
		"--source-max", "2", "--keystores=false", "--gpu-subtree-height", "10")...)
	require.Equal(t, 0, res.code, res.stderr)

	gpuKeys := requireFile(t, gpuBase+".bin")
	gpuStates := requireFile(t, gpuBase+".vrf")

	t.Run("gpu", func(t *testing.T) {
		assert.Equal(t, gpuBase+".bin\n", res.stdout)
		assert.Equal(t, 1, res.registries)

		assert.NotContains(t, res.stderr, "WARNING", "no key is over a full range")
		assert.Contains(t, res.stderr, gpuHashing)
		assert.Contains(t, res.stderr, `msg="no metal gpu: no metal driver"`)
		assert.Contains(t, res.stderr, "command=pq-keys")
		assert.NotContains(t, res.stderr, "abandon", "the mnemonic is not logged")

		assert.EqualValues(t, 2, f.cudaCounts.opened.Load())
		assert.EqualValues(t, 2, f.cudaCounts.trees.Load(), "one job per account")
		assert.Zero(t, f.cudaCounts.xmssJobs.Load(), "a key over 16 leaves has no node for a gpu")
		assert.NotContains(t, res.stderr, "hashing leanXMSS keys")
		assert.Equal(t, []int{10, 10}, f.cudaCounts.openedHeights())
		f.cudaCounts.requireAllClosedOnce(t)
		assert.Empty(t, f.openclCounts.openedHeights(), "auto uses the first backend only")

		require.Len(t, gpuKeys, 2*keygen.KeyRecordSize)
		require.Len(t, gpuStates, 2*stateSize)
		assert.Len(t, requireFile(t, gpuBase+".xmss"), 2*xmss.CacheSize(testLeaves))
		assert.Equal(t, `{"generation":0,"leanvm":"0.27","xmss_leaves":"0:15","vrf_slots":"0:262144"}`+"\n",
			string(requireFile(t, gpuBase+".json")))
		assert.NoDirExists(t, filepath.Join(gpuOut, "keys"))

		for account := range 2 {
			record := gpuKeys[account*keygen.KeyRecordSize:][:keygen.KeyRecordSize]

			assert.NotEqual(t, make([]byte, 40), record[:40], "public key of account %d", account)
			assert.Equal(t, gpuStates[account*stateSize:][:40], record[40:],
				"VRF root of account %d", account)
		}

		// The keys the GPUs hashed are the keys of the VRF seeds of the accounts.
		seed, err := mnemonic.Seed(testMnemonic, "")
		require.NoError(t, err)

		seeds, err := erc8517.Derive(seed, testChainID, erc8517.RoleValidator, 1, 0)
		require.NoError(t, err)

		want, err := vrf.ComputeKey(t.Context(), *seeds.VRF, testSlots)
		require.NoError(t, err)
		assert.Equal(t, want.Root[:], gpuStates[stateSize:][:40])
		assert.Equal(t, want.Cache, gpuStates[stateSize+40:])
	})

	cpuRuns := []struct {
		name      string
		providers []gpu.Provider
		gpu       string
		stderr    []string
	}{
		{name: "off", providers: f.providers, gpu: "off"},
		{
			name: "auto without a gpu", providers: noGPUProviders(), gpu: "auto",
			stderr: []string{
				`msg="no metal gpu: no metal driver"`,
				`msg="no cuda gpu: no cuda driver"`,
				`msg="no opencl gpu: no opencl driver"`,
			},
		},
	}
	for _, c := range cpuRuns {
		t.Run(c.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "out")
			base := pqKeysBase(t, out, erc8517.RoleValidator)

			res := runWithProviders(t.Context(), c.providers, pqKeysArgs(out,
				"--source-max", "1", "--keystores=false", "--xmss-cache=false", "--gpu", c.gpu)...)
			require.Equal(t, 0, res.code, res.stderr)

			assert.Equal(t, base+".bin\n", res.stdout)
			assert.NotContains(t, res.stderr, "WARNING")
			assert.Contains(t, res.stderr, cpuHashing)
			assert.NotContains(t, res.stderr, "on the gpu")

			for _, line := range c.stderr {
				assert.Contains(t, res.stderr, line)
			}

			// The files of the CPU are the files of the GPUs.
			assert.Equal(t, gpuKeys[:keygen.KeyRecordSize], requireFile(t, base+".bin"))
			assert.Equal(t, gpuStates[:stateSize], requireFile(t, base+".vrf"))
			assert.NoFileExists(t, base+".xmss")

			assert.EqualValues(t, 2, f.cudaCounts.opened.Load(), "no further gpu was opened")
		})
	}
}

// TestPQKeysCommandXMSSOnGPU generates leanXMSS keys over a range that has whole nodes
// of the cache, which GPUs hash, and compares the files with those of leanVM.
func TestPQKeysCommandXMSSOnGPU(t *testing.T) {
	requireLeanXMSS(t)

	const (
		// Two whole cache nodes for each GPU job.
		leaves     = "0:2047"
		gpuHashing = `msg="hashing leanXMSS keys on the gpu (cuda:0 (reference a), cuda:1 (reference b))"`
		cpuHashing = `msg="hashing leanXMSS keys on the cpu: no gpu in use"`
	)

	f := newPQKeysFixture()
	gpuOut := filepath.Join(t.TempDir(), "out")
	gpuBase := pqKeysBase(t, gpuOut, erc8517.RoleBuilder)

	// Builders have no VRF key: the GPUs are opened for the leanXMSS keys alone.
	res := runWithProviders(t.Context(), f.providers, pqKeysArgs(gpuOut,
		"--role", "builder", "--source-max", "3", "--xmss-leaves", leaves)...)
	require.Equal(t, 0, res.code, res.stderr)

	assert.Equal(t, gpuBase+".bin\n", res.stdout)
	assert.Equal(t, 1, res.registries)
	assert.Contains(t, res.stderr, gpuHashing)
	assert.NotContains(t, res.stderr, "hashing VRF keys")
	assert.NotContains(t, res.stderr, "WARNING")

	assert.EqualValues(t, 2, f.cudaCounts.opened.Load())
	assert.EqualValues(t, 3, f.cudaCounts.xmssJobs.Load(), "one job per account")
	assert.Zero(t, f.cudaCounts.trees.Load())
	f.cudaCounts.requireAllClosedOnce(t)

	gpuKeys := requireFile(t, gpuBase+".bin")
	require.Len(t, gpuKeys, 3*keygen.KeyRecordSize)
	assert.Equal(t, `{"generation":0,"leanvm":"0.27","xmss_leaves":"0:2047"}`+"\n", string(requireFile(t, gpuBase+".json")))

	keystores, err := filepath.Glob(filepath.Join(gpuOut, "keys", "*", "voting-keystore.json"))
	require.NoError(t, err)
	assert.Empty(t, keystores)

	t.Run("the files of leanVM", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "out")
		base := pqKeysBase(t, out, erc8517.RoleBuilder)

		res := runWithProviders(t.Context(), noGPUProviders(), pqKeysArgs(out,
			"--role", "builder", "--source-max", "3", "--xmss-leaves", leaves)...)
		require.Equal(t, 0, res.code, res.stderr)

		assert.Contains(t, res.stderr, cpuHashing)
		assert.Equal(t, gpuKeys, requireFile(t, base+".bin"))
		assert.Equal(t, requireFile(t, gpuBase+".xmss"), requireFile(t, base+".xmss"))
	})

	t.Run("validators hash both keys on the gpus", func(t *testing.T) {
		f := newPQKeysFixture()
		out := filepath.Join(t.TempDir(), "out")

		res := runWithProviders(t.Context(), f.providers, pqKeysArgs(out,
			"--source-max", "2", "--xmss-leaves", leaves, "--keystores=false")...)
		require.Equal(t, 0, res.code, res.stderr)

		assert.Contains(t, res.stderr, gpuHashing)
		assert.Contains(t, res.stderr, "hashing VRF keys on the gpu")
		assert.EqualValues(t, 2, f.cudaCounts.opened.Load(), "one worker per gpu hashes both")
		assert.EqualValues(t, 2, f.cudaCounts.xmssJobs.Load())
		assert.EqualValues(t, 2, f.cudaCounts.trees.Load())
		f.cudaCounts.requireAllClosedOnce(t)
	})

	t.Run("a gpu that hashes wrong", func(t *testing.T) {
		f := newPQKeysFixture()
		f.cuda[0].corruptNode = true

		res := runWithProviders(t.Context(), f.providers, pqKeysArgs(t.TempDir(),
			"--role", "builder", "--source-max", "1", "--xmss-leaves", leaves, "--gpu", "cuda:0")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Contains(t, res.stderr, "\nfailed to generate post-quantum keys: "+
			"failed to build the leanXMSS key of account 0 on cuda:0 (reference a): "+
			"gpu hashed node 0 of level 10 to ")
		f.cudaCounts.requireAllClosedOnce(t)
	})
}

// TestPQKeysCommandWithoutVRF checks that no GPU is looked for, and no warning
// printed, when no VRF key is hashed and the leanXMSS keys have no node for a GPU: --gpu cuda fails on this machine otherwise.
func TestPQKeysCommandWithoutVRF(t *testing.T) {
	requireLeanXMSS(t)

	cases := []struct {
		name      string
		role      erc8517.Role
		args      []string
		keystores int
		caches    int
	}{
		{
			name: "builder", role: erc8517.RoleBuilder,
			args: []string{"--role", "builder"}, keystores: 0, caches: 1,
		},
		{
			name: "validator without vrf", role: erc8517.RoleValidator,
			args: []string{"--vrf=false", "--keystores=false", "--xmss-cache=false"},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()

			out := filepath.Join(t.TempDir(), "out")
			base := pqKeysBase(t, out, c.role)
			args := append(pqKeysArgs(out, "--source-max", "1", "--gpu", "cuda"), c.args...)

			res := runWithProviders(t.Context(), noGPUProviders(), args...)
			require.Equal(t, 0, res.code, res.stderr)

			assert.Equal(t, base+".bin\n", res.stdout)
			assert.Zero(t, res.registries, "no gpu was looked for")
			assert.NotContains(t, res.stderr, "WARNING")
			assert.NotContains(t, res.stderr, "hashing VRF keys")

			keys := requireFile(t, base+".bin")
			require.Len(t, keys, keygen.KeyRecordSize)
			assert.NotEqual(t, make([]byte, 40), keys[:40])
			assert.Equal(t, make([]byte, 40), keys[40:], "no VRF root")
			assert.NoFileExists(t, base+".vrf")
			assert.Equal(t, `{"generation":0,"leanvm":"0.27","xmss_leaves":"0:15"}`+"\n", string(requireFile(t, base+".json")))

			if c.caches > 0 {
				assert.Len(t, requireFile(t, base+".xmss"), c.caches*xmss.CacheSize(testLeaves))
			} else {
				assert.NoFileExists(t, base+".xmss")
			}

			keystores, err := filepath.Glob(filepath.Join(out, "keys", "*", "voting-keystore.json"))
			require.NoError(t, err)
			assert.Len(t, keystores, c.keystores)

			secrets, err := filepath.Glob(filepath.Join(out, "secrets", "*"))
			require.NoError(t, err)
			assert.Len(t, secrets, c.keystores)
		})
	}
}

// TestPQKeysCommandGPUErrors covers the GPUs that fail a run before a key is made.
func TestPQKeysCommandGPUErrors(t *testing.T) {
	requireLeanXMSS(t)

	t.Run("a backend that is not available", func(t *testing.T) {
		out := filepath.Join(t.TempDir(), "out")

		res := runWithProviders(t.Context(), noGPUProviders(),
			pqKeysArgs(out, "--source-max", "1", "--gpu", "cuda")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Equal(t, "failed to open the gpu: no cuda gpu: no cuda driver\n", res.stderr)
		assert.NoDirExists(t, out)
	})

	t.Run("an unknown gpu", func(t *testing.T) {
		res := runWithProviders(t.Context(), newPQKeysFixture().providers,
			pqKeysArgs(t.TempDir(), "--source-max", "1", "--gpu", "vulkan")...)

		assert.Equal(t, 1, res.code)
		assert.Equal(t, "failed to open the gpu: unknown gpu \"vulkan\"\n", res.stderr)
	})

	t.Run("a device that does not open", func(t *testing.T) {
		f := newPQKeysFixture()
		f.cuda[1].openErr = errors.New("out of memory")

		out := filepath.Join(t.TempDir(), "out")

		res := runWithProviders(t.Context(), f.providers,
			pqKeysArgs(out, "--source-max", "1", "--gpu", "cuda")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Equal(t, "failed to open the gpu: cuda:1: out of memory\n", res.stderr)
		assert.NoDirExists(t, out)

		assert.EqualValues(t, 1, f.cudaCounts.opened.Load(), "cuda:0 was open")
		f.cudaCounts.requireAllClosedOnce(t)
	})

	t.Run("a gpu that hashes wrong", func(t *testing.T) {
		f := newPQKeysFixture()
		f.cuda[0].corruptNode = true

		res := runWithProviders(t.Context(), f.providers, pqKeysArgs(t.TempDir(),
			"--source-max", "1", "--gpu", "cuda:0", "--keystores=false", "--xmss-cache=false")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Contains(t, res.stderr, "\nfailed to generate post-quantum keys: ")
		assert.Contains(t, res.stderr, "gpu hashed node 0 at height 10 to ")

		assert.EqualValues(t, 1, f.cudaCounts.opened.Load())
		f.cudaCounts.requireAllClosedOnce(t)
	})
}

func TestPQKeysCommandCancelled(t *testing.T) {
	requireLeanXMSS(t)

	t.Run("before the start", func(t *testing.T) {
		f := newPQKeysFixture()
		out := filepath.Join(t.TempDir(), "out")

		res := runWithProviders(cancelledContext(t), f.providers,
			pqKeysArgs(out, "--source-max", "1")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Equal(t, "context canceled\n", res.stderr)
		assert.Zero(t, res.registries)
		assert.NoDirExists(t, out)
	})

	t.Run("while hashing", func(t *testing.T) {
		f := newPQKeysFixture()

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		f.cuda[1].beforeTree = cancel

		// One GPU only, so that it is the one that gets the key.
		res := runWithProviders(ctx, f.providers, pqKeysArgs(t.TempDir(),
			"--source-max", "1", "--gpu", "cuda:1", "--keystores=false", "--xmss-cache=false")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.True(t, strings.HasSuffix(res.stderr, "\ncontext canceled\n"), res.stderr)
		assert.NotContains(t, res.stderr, "failed to generate")
		assert.NotContains(t, res.stderr, "WARNING")

		assert.EqualValues(t, 1, f.cudaCounts.opened.Load())
		f.cudaCounts.requireAllClosedOnce(t)
	})

	// Keys over a full range are announced with the warning. The run is stopped when
	// the GPU gets the first key, which no test can wait for.
	t.Run("while hashing a key over all slots", func(t *testing.T) {
		f := newPQKeysFixture()

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		f.cuda[1].beforeTree = cancel

		res := runWithProviders(ctx, f.providers, pqKeysArgs(t.TempDir(),
			"--source-max", "1", "--gpu", "cuda:1", "--keystores=false", "--xmss-cache=false",
			"--vrf-slots", "full")...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.True(t, strings.HasPrefix(res.stderr, pqKeysWarning), res.stderr)
		assert.True(t, strings.HasSuffix(res.stderr, "\ncontext canceled\n"), res.stderr)

		f.cudaCounts.requireAllClosedOnce(t)
	})
}

// TestPQKeysCommandUnsupported is the pq-keys of a build without cgo.
func TestPQKeysCommandUnsupported(t *testing.T) {
	if xmss.Supported {
		t.Skip("this build has leanXMSS support")
	}

	f := newPQKeysFixture()
	out := filepath.Join(t.TempDir(), "out")

	for _, extra := range [][]string{nil, {"--role", "builder"}, {"--gpu", "off"}} {
		args := append(pqKeysArgs(out, "--source-max", "1"), extra...)

		res := runWithProviders(t.Context(), f.providers, args...)

		assert.Equal(t, 1, res.code)
		assert.Empty(t, res.stdout)
		assert.Equal(t, "this build has no leanXMSS support: rebuild with cgo\n", res.stderr)
		assert.Equal(t, xmss.ErrUnsupported.Error()+"\n", res.stderr)
		assert.Zero(t, res.registries, "no gpu was looked for")
	}

	assert.Empty(t, f.cudaCounts.openedHeights())
	assert.NoDirExists(t, out)
}

// TestPQKeysCommandErrors covers the flags that are rejected before any work.
func TestPQKeysCommandErrors(t *testing.T) {
	valid := func(extra ...string) []string {
		return append([]string{
			"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
			"--xmss-leaves", testXMSSLeaves, "--vrf-slots", "0:255",
		}, extra...)
	}

	cases := []struct {
		name string
		args []string
		// needsXMSS marks the flags the generator rejects, which a build without
		// leanXMSS does not get to.
		needsXMSS bool
		stderr    string
	}{
		{
			name:   "no chain ID",
			args:   []string{"--mnemonic", testMnemonic, "--source-max", "1", "--xmss-leaves", "0:15"},
			stderr: `required flag(s) "chain-id" not set`,
		},
		{
			name:   "no leaves",
			args:   []string{"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1"},
			stderr: `at least one of the flags in the group [xmss-leaves xmss-log-lifetime] is required`,
		},
		{
			name: "no slots for validators",
			args: []string{
				"--mnemonic", testMnemonic, "--chain-id", "1", "--source-max", "1",
				"--xmss-leaves", "0:15",
			},
			stderr: "validators need --vrf-slots or --vrf-log-lifetime unless --vrf=false",
		},
		{
			name:   "leaves that are no range",
			args:   valid("--xmss-leaves", "16"),
			stderr: `bad --xmss-leaves: bad range "16": want first:last or full`,
		},
		{
			name:   "empty leaves",
			args:   valid("--xmss-leaves", ""),
			stderr: `bad --xmss-leaves: bad range "": want first:last or full`,
		},
		{
			name:   "reversed leaves",
			args:   valid("--xmss-leaves", "16:15"),
			stderr: "bad --xmss-leaves: bad range 16:15: the last index is before the first",
		},
		{
			name:   "slots past the tree",
			args:   valid("--vrf-slots", "0:4294967296"),
			stderr: `bad --vrf-slots: bad range "0:4294967296": the last index is not a number below 2^32`,
		},
		{
			name:   "reversed slots",
			args:   valid("--vrf-slots", "2:1"),
			stderr: "bad --vrf-slots: bad range 2:1: the last index is before the first",
		},
		{
			name:   "unknown role",
			args:   valid("--role", "proposer"),
			stderr: `bad role: unknown role "proposer", expected validator or builder`,
		},
		{
			name:   "no worker",
			args:   valid("--max-parallel", "0"),
			stderr: "invalid max-parallel 0",
		},
		{
			name:   "negative workers",
			args:   valid("--max-parallel", "-2"),
			stderr: "invalid max-parallel -2",
		},
		{
			name:   "reversed range",
			args:   valid("--source-min", "2"),
			stderr: "invalid range: source-max 1 is below source-min 2",
		},
		{
			name:   "negative subtree height",
			args:   valid("--gpu-subtree-height", "-1"),
			stderr: "invalid gpu subtree height -1: must be between 10 and 16",
		},
		{
			name:   "subtree height above the kernel limit",
			args:   valid("--gpu-subtree-height", "17"),
			stderr: "invalid gpu subtree height 17: must be between 10 and 16",
		},
		{
			name:   "subtree height below a secret batch",
			args:   valid("--gpu-subtree-height", "9"),
			stderr: "invalid gpu subtree height 9: must be between 10 and 16",
		},
		{
			name:   "no mnemonic",
			args:   valid("--mnemonic", ""),
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name:   "invalid mnemonic",
			args:   valid("--mnemonic", "abandon abandon"),
			stderr: "bad mnemonic: mnemonic is not valid",
		},
		{
			name:      "empty range",
			args:      valid("--source-max", "0"),
			needsXMSS: true,
			stderr:    "empty account range [0, 0)",
		},
		{
			name:      "chain ID 0",
			args:      valid("--chain-id", "0"),
			needsXMSS: true,
			stderr:    "chain ID 0 out of range [1, 2147483648)",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.needsXMSS {
				requireLeanXMSS(t)
			}

			f := newPQKeysFixture()
			out := filepath.Join(t.TempDir(), "out")

			res := runWithProviders(t.Context(), f.providers,
				append([]string{"pq-keys", "--out-loc", out}, c.args...)...)

			assert.Equal(t, 1, res.code)
			assert.Empty(t, res.stdout)
			// No warning banner either: nothing was started.
			assert.Equal(t, c.stderr+"\n", res.stderr)
			assert.Zero(t, res.registries)
			assert.NoDirExists(t, out)
		})
	}
}

func TestOpenWorkers(t *testing.T) {
	errNoMemory := errors.New("out of memory")

	cases := []struct {
		name     string
		selector string
		// broken are the indexes of the CUDA devices that do not open.
		broken []int
		// unavailable makes the machine one without usable backend.
		unavailable bool
		height      int

		names    []string
		opened   int64
		warnings []string
		err      string
	}{
		{name: "off", selector: "off"},
		{
			name: "auto", selector: "auto", opened: 2,
			names: []string{"cuda:0 (reference a)", "cuda:1 (reference b)"},
		},
		{
			name: "all", selector: " ALL ", opened: 3, height: 12,
			names: []string{
				"cuda:0 (reference a)", "cuda:1 (reference b)", "opencl:0 (reference c)",
			},
		},
		{
			name: "devices in the order given", selector: "opencl:0,cuda:1", opened: 2,
			names: []string{"opencl:0 (reference c)", "cuda:1 (reference b)"},
		},
		{
			name: "auto skips a gpu that does not open", selector: "auto", broken: []int{0},
			opened: 1, names: []string{"cuda:1 (reference b)"},
			warnings: []string{"not using cuda:0 (reference a): failed to open it"},
		},
		{
			name: "auto falls back to the cpu", selector: "auto", broken: []int{0, 1},
			warnings: []string{
				"not using cuda:0 (reference a): failed to open it",
				"not using cuda:1 (reference b): failed to open it",
			},
		},
		{
			name: "all skips a gpu that does not open", selector: "all", broken: []int{1},
			opened: 2, names: []string{"cuda:0 (reference a)", "opencl:0 (reference c)"},
			warnings: []string{"not using cuda:1 (reference b): failed to open it"},
		},
		{
			name: "a named backend must open", selector: "cuda", broken: []int{1}, opened: 1,
			err: "cuda:1: out of memory",
		},
		{
			name: "a named device must open", selector: "opencl:0,cuda:0", broken: []int{0},
			opened: 1, err: "cuda:0: out of memory",
		},
		{
			name: "all with a named device must open", selector: "all,cuda:1", broken: []int{1},
			opened: 1, err: "cuda:1: out of memory",
		},
		{name: "auto without a backend", selector: "auto", unavailable: true},
		{name: "all without a backend", selector: "all", unavailable: true},
		{
			name: "a named backend must exist", selector: "cuda", unavailable: true,
			err: "no cuda gpu: no cuda driver",
		},
		{name: "an unknown gpu", selector: "vulkan", err: `unknown gpu "vulkan"`},
		{
			name: "auto with another gpu", selector: "auto,cuda",
			err: `gpu "auto" cannot be combined with other gpus`,
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f := newPQKeysFixture()
			// All devices on one counter.
			f.opencl.counts = f.cudaCounts

			for _, index := range c.broken {
				f.cuda[index].openErr = errNoMemory
			}

			providers := f.providers
			if c.unavailable {
				providers = noGPUProviders()
			}

			log, hook := logrustest.NewNullLogger()

			workers, err := openWorkers(t.Context(), log, gpu.NewRegistry(log, providers...),
				c.selector, c.height)

			if c.err != "" {
				require.EqualError(t, err, c.err)
				assert.Nil(t, workers)
				assert.Equal(t, c.opened, f.cudaCounts.opened.Load())
				// What was open when the error came is closed again.
				f.cudaCounts.requireAllClosedOnce(t)

				return
			}

			require.NoError(t, err)

			names := make([]string, 0, len(workers))

			for _, worker := range workers {
				names = append(names, workerName(worker))

				// The hasher and the builder of a GPU name it the same way.
				assert.Equal(t, workerName(worker), vrf.NewDeviceHasher(worker).Name())
				assert.Equal(t, workerName(worker), xmss.NewDeviceBuilder(worker).Name())
			}

			// In the order of the selector, which is the order of the log line.
			assert.Equal(t, strings.Join(c.names, ", "), strings.Join(names, ", "))
			assert.Equal(t, strings.Join(c.names, ", "), workerNames(workers))
			assert.Len(t, workers, len(c.names))

			warnings := warningEntries(hook)
			require.Len(t, warnings, len(c.warnings))

			for i, entry := range warnings {
				assert.Equal(t, c.warnings[i], entry.Message)
				assert.Equal(t, errNoMemory, entry.Data[logrus.ErrorKey])
				assert.Contains(t, c.warnings[i], entry.Data["device"])
			}

			for _, height := range f.cudaCounts.openedHeights() {
				assert.Equal(t, c.height, height)
			}

			// The workers are open until the caller closes them.
			assert.Equal(t, c.opened, f.cudaCounts.opened.Load())
			assert.Zero(t, f.cudaCounts.closed.Load())

			if len(workers) > 0 {
				seed := [32]byte{1}

				want, err := vrf.ComputeKey(t.Context(), seed, testSlots)
				require.NoError(t, err)

				got, err := vrf.NewDeviceHasher(workers[0]).Key(t.Context(), seed, testSlots)
				require.NoError(t, err)
				assert.Equal(t, want, got)
			}

			closeWorkers(log, workers)
			f.cudaCounts.requireAllClosedOnce(t)
		})
	}
}

func TestOpenWorkersCancelled(t *testing.T) {
	log, hook := logrustest.NewNullLogger()

	t.Run("before the devices are listed", func(t *testing.T) {
		f := newPQKeysFixture()
		registry := gpu.NewRegistry(log, f.providers...)

		// The registry reports a backend it cannot list in a stopped run as not usable.
		_, err := openWorkers(cancelledContext(t), log, registry, "cuda", 0)
		require.ErrorIs(t, err, context.Canceled)

		assert.Empty(t, f.cudaCounts.openedHeights())
	})

	// A run that is stopped while it opens the GPUs fails for every selector: the
	// GPUs that did not open are not skipped.
	for _, selector := range []string{"auto", "all", "cuda"} {
		t.Run("while opening, "+selector, func(t *testing.T) {
			hook.Reset()

			f := newPQKeysFixture()
			registry := gpu.NewRegistry(log, f.providers...)

			devices, err := registry.Resolve(t.Context(), selector)
			require.NoError(t, err)
			require.GreaterOrEqual(t, len(devices), 2)

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			// cuda:0 opens; the stop arrives before cuda:1 is opened.
			workers, err := openWorkers(ctx, log, &cancellingRegistry{Registry: registry, cancel: cancel},
				selector, 0)
			require.ErrorIs(t, err, context.Canceled)
			assert.Nil(t, workers)
			assert.Empty(t, warningEntries(hook), "nothing is skipped")
			f.cudaCounts.requireAllClosedOnce(t)
		})
	}
}

// warningEntries returns the warnings a test logger recorded.
func warningEntries(hook *logrustest.Hook) []*logrus.Entry {
	entries := hook.AllEntries()
	warnings := make([]*logrus.Entry, 0, len(entries))

	for _, entry := range entries {
		if entry.Level == logrus.WarnLevel {
			warnings = append(warnings, entry)
		}
	}

	return warnings
}

// cancellingRegistry resolves like the registry it wraps and returns devices of which
// the second stops the run when it is opened.
type cancellingRegistry struct {
	gpu.Registry

	cancel context.CancelFunc
}

func (r *cancellingRegistry) Resolve(ctx context.Context, selector string) ([]gpu.Device, error) {
	devices, err := r.Registry.Resolve(ctx, selector)
	if err != nil || len(devices) < 2 {
		return devices, err
	}

	devices[1] = &cancellingDevice{Device: devices[1], cancel: r.cancel}

	return devices, nil
}

// cancellingDevice stops the run and then opens the device it wraps, which refuses.
type cancellingDevice struct {
	gpu.Device

	cancel context.CancelFunc
}

func (d *cancellingDevice) Open(
	ctx context.Context, log logrus.FieldLogger, opts gpu.Options,
) (gpu.Worker, error) {
	d.cancel()

	return d.Device.Open(ctx, log, opts)
}

func TestLenientSelector(t *testing.T) {
	cases := map[string]bool{
		"auto":         true,
		"all":          true,
		"AUTO":         true,
		" all ":        true,
		"all,all":      true,
		"off":          false,
		"cuda":         false,
		"cuda:0":       false,
		"all,cuda:0":   false,
		"metal,opencl": false,
		"":             false,
		"all,":         false,
	}
	for selector, want := range cases {
		assert.Equal(t, want, lenientSelector(selector), "selector %q", selector)
	}
}

// TestPQKeysFlags pins the flags, their defaults and their help texts.
func TestPQKeysFlags(t *testing.T) {
	cmd := findCommand(t, "pq-keys")

	assert.Equal(t, "pq-keys", cmd.Use)
	assert.Equal(t, "Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, "+
		"leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range of "+
		"leanXMSS leaves and a range of VRF slots.", cmd.Short)

	assert.Equal(t, map[string]flagSpec{
		"xmss-log-lifetime": {"", "ERC-8519 log lifetime `b` (0 through 32). Use the first 2^b leaves. Alternative to --xmss-leaves."},
		"vrf-log-lifetime":  {"", "ERC-8519 log lifetime `b` (0 through 32). Use the first 2^b slots. Alternative to --vrf-slots."},
		"generation":        {"0", generationUsage},
		"devnet-pruning":    {"false", devnetPruningUsage},
		"mnemonic":          {"", "Mnemonic to derive the post-quantum seeds from."},
		"passphrase":        {"", "Optional BIP-39 passphrase of the mnemonic."},
		"chain-id": {
			"0",
			"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 " +
				"for mainnet.",
		},
		"role": {
			"validator", "Role of the accounts: validator or builder. Builders have no VRF key.",
		},
		"source-min": {"0", "Minimum account index in HD path range (incl.)"},
		"source-max": {"0", "Maximum account index in HD path range (excl.)"},
		"out-loc": {
			"assigned_data",
			"Path of the output data: the key files, and the keys and secrets dirs of the " +
				"keystores. An existing output is completed, not overwritten.",
		},
		"vrf": {
			"true",
			"Hash the VRF key of every validator, for its VRF root and its VRF cache. " +
				"Disable to generate validator public keys without keystores.",
		},
		"xmss-leaves": {
			"",
			"Leaves the leanXMSS keys are built over: 0:last (2^b leaves), or full. " +
				"The public key of an account depends on the range: use the range of the " +
				"network. full uses the default lifetime: minutes per account on a " +
				"fast GPU, more than a day per account without one.",
		},
		"vrf-slots": {
			"",
			"Slots the VRF keys of validators are built over: first:last, both included, " +
				"or full. The VRF root of an account depends on the range: use the range of " +
				"the network. full uses the default lifetime and hashes 2^32 slots " +
				"per account.",
		},
		"keystores": {"true", "Write ERC-8519 keystores and passwords. Enabled for full trees and supported development ranges when pruning is enabled."},
		"xmss-cache": {
			"true",
			"Write the leanXMSS tree cache of every account, which a validator client loads " +
				"instead of building the key.",
		},
		"max-parallel": {
			strconv.Itoa(runtime.NumCPU()),
			"Maximum number of accounts processed concurrently during CPU leanXMSS generation and keystore export.",
		},
		"gpu": {
			"auto",
			"GPUs to hash the leanXMSS and VRF keys on: auto (all GPUs of the first of metal, cuda and " +
				"opencl this machine has, else the cpu), off, all, metal, cuda, opencl, or " +
				"devices like cuda:0,opencl:1 (see the devices command).",
		},
		"gpu-subtree-height": {
			"0",
			"Height of the subtrees each GPU thread hashes on its own, to tune the GPU " +
				"throughput: 10 to 16. 0 is the default of the GPU kind.",
		},
	}, localFlags(cmd))

	assert.True(t, cmd.Flags().Lookup("gpu-subtree-height").Hidden)

	for _, name := range []string{"gpu", "vrf", "max-parallel", "xmss-leaves", "vrf-slots"} {
		assert.False(t, cmd.Flags().Lookup(name).Hidden, name)
	}

	// The banner is 80 columns wide.
	lines := splitLines(pqKeysWarning)
	require.Len(t, lines, 10)
	assert.Empty(t, lines[0])
	assert.Equal(t, strings.Repeat("!", 80), lines[1])
	assert.Equal(t, strings.Repeat("!", 80), lines[9])
	assert.Equal(t,
		"!!  WARNING: KEYS OVER A FULL RANGE TAKE A LONG TIME                          !!", lines[2])

	for _, line := range lines[1:] {
		assert.Len(t, line, 80, line)
		assert.True(t, strings.HasPrefix(line, "!!") && strings.HasSuffix(line, "!!"), line)
	}
}
