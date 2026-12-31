package cli

import (
	"context"
	"errors"
	"testing"

	logrustest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const gibibyte = 1 << 30

// devicesFixture is a machine without Metal, with two CUDA GPUs and one OpenCL GPU.
type devicesFixture struct {
	counts    *deviceCounts
	cuda      []*countingDevice
	opencl    *countingDevice
	providers []gpu.Provider
}

func newDevicesFixture() *devicesFixture {
	counts := &deviceCounts{}

	f := &devicesFixture{
		counts: counts,
		cuda: []*countingDevice{
			newCountingDevice(counts, gpu.Info{
				Backend: gpu.BackendCUDA, Index: 0, Name: "Reference GPU", Vendor: "NVIDIA",
				Memory: 24 * gibibyte,
			}),
			// No memory size: the column stays empty.
			newCountingDevice(counts, gpu.Info{
				Backend: gpu.BackendCUDA, Index: 1, Name: "Ref",
			}),
		},
		opencl: newCountingDevice(counts, gpu.Info{
			Backend: gpu.BackendOpenCL, Index: 0, Name: "Reference CL",
			// Not a whole number of MiB: the size is rounded down.
			Memory: 8*gibibyte + mebibyte - 1,
		}),
	}

	f.providers = []gpu.Provider{
		gputest.NewReferenceProvider(gpu.BackendMetal, errors.New("no metal here")),
		gputest.NewReferenceProvider(gpu.BackendCUDA, nil, f.cuda[0], f.cuda[1]),
		gputest.NewReferenceProvider(gpu.BackendOpenCL, nil, f.opencl),
	}

	return f
}

func TestDevicesCommand(t *testing.T) {
	t.Run("lists the devices and the unavailable backends", func(t *testing.T) {
		f := newDevicesFixture()

		res := runWithProviders(t.Context(), f.providers, "devices")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Empty(t, res.stderr)
		assert.Equal(t, ""+
			"cuda:0    Reference GPU  24576 MiB\n"+
			"cuda:1    Ref\n"+
			"opencl:0  Reference CL    8192 MiB\n"+
			"no metal gpu: no metal here\n",
			res.stdout)
		assert.Zero(t, f.counts.opened.Load(), "listing opens no device")
	})

	t.Run("one device", func(t *testing.T) {
		device := gputest.NewReferenceDevice(gpu.Info{
			Backend: gpu.BackendCUDA, Name: "NVIDIA GeForce RTX 5090", Memory: 32607 * mebibyte,
		})

		res := runWithProviders(t.Context(), []gpu.Provider{
			gputest.NewReferenceProvider(gpu.BackendCUDA, nil, device),
		}, "devices")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Equal(t, "cuda:0  NVIDIA GeForce RTX 5090  32607 MiB\n", res.stdout)
	})

	t.Run("no memory size known", func(t *testing.T) {
		res := runWithProviders(t.Context(), []gpu.Provider{
			gputest.NewReferenceProvider(gpu.BackendOpenCL, nil,
				gputest.NewReferenceDevice(gpu.Info{Backend: gpu.BackendOpenCL, Name: "a"}),
				gputest.NewReferenceDevice(gpu.Info{Backend: gpu.BackendOpenCL, Index: 10, Name: "bb"}),
			),
		}, "devices", "--selftest")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Equal(t, "opencl:0   a   ok\nopencl:10  bb  ok\n", res.stdout)
	})

	t.Run("no gpu", func(t *testing.T) {
		// The reasons come in the order metal, cuda, opencl, whatever the registry's is.
		providers := []gpu.Provider{
			gputest.NewReferenceProvider(gpu.BackendOpenCL, errors.New("no ICD loader")),
			gputest.NewReferenceProvider(gpu.BackendCUDA, errors.New("no driver")),
			gputest.NewReferenceProvider("vulkan", errors.New("not written")),
			gputest.NewReferenceProvider(gpu.BackendMetal, errors.New("not a Mac")),
			gputest.NewReferenceProvider("amiga", errors.New("too old")),
		}

		for _, args := range [][]string{{"devices"}, {"devices", "--selftest"}} {
			res := runWithProviders(t.Context(), providers, args...)

			require.Equal(t, 0, res.code, res.stderr)
			assert.Empty(t, res.stderr)
			assert.Equal(t, ""+
				"no metal gpu: not a Mac\n"+
				"no cuda gpu: no driver\n"+
				"no opencl gpu: no ICD loader\n"+
				"no amiga gpu: too old\n"+
				"no vulkan gpu: not written\n"+
				"no gpu found, the cpu is used\n",
				res.stdout)
		}
	})

	t.Run("no backend", func(t *testing.T) {
		res := runWithProviders(t.Context(), nil, "devices")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Equal(t, "no gpu found, the cpu is used\n", res.stdout)
	})

	t.Run("a backend without devices", func(t *testing.T) {
		res := runWithProviders(t.Context(), []gpu.Provider{
			gputest.NewReferenceProvider(gpu.BackendCUDA, nil),
		}, "devices")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Equal(t, "no gpu found, the cpu is used\n", res.stdout)
	})

	t.Run("cancelled", func(t *testing.T) {
		f := newDevicesFixture()

		for _, args := range [][]string{{"devices"}, {"devices", "--selftest"}} {
			res := runWithProviders(cancelledContext(t), f.providers, args...)

			assert.Equal(t, 1, res.code)
			assert.Empty(t, res.stdout)
			assert.Equal(t, "context canceled\n", res.stderr)
		}

		assert.Zero(t, f.counts.opened.Load())
	})
}

func TestDevicesSelftest(t *testing.T) {
	t.Run("ok", func(t *testing.T) {
		f := newDevicesFixture()

		res := runWithProviders(t.Context(), f.providers, "devices", "--selftest")

		require.Equal(t, 0, res.code, res.stderr)
		assert.Empty(t, res.stderr)
		assert.Equal(t, ""+
			"cuda:0    Reference GPU  24576 MiB  ok\n"+
			"cuda:1    Ref                       ok\n"+
			"opencl:0  Reference CL    8192 MiB  ok\n"+
			"no metal gpu: no metal here\n",
			res.stdout)

		assert.EqualValues(t, 3, f.counts.opened.Load())
		assert.EqualValues(t, 3, f.counts.trees.Load(), "one job per device")
		f.counts.requireAllClosedOnce(t)
		// The devices are opened with the subtree height of their backend.
		assert.Equal(t, []int{0, 0, 0}, f.counts.openedHeights())
	})

	t.Run("failures", func(t *testing.T) {
		f := newDevicesFixture()
		f.cuda[0].openErr = errors.New("out of memory")
		f.cuda[1].corruptNode = true

		res := runWithProviders(t.Context(), f.providers, "devices", "--selftest")

		assert.Equal(t, 1, res.code)
		assert.Equal(t, "the selftest failed on 2 of 3 gpu(s)\n", res.stderr)

		lines := splitLines(res.stdout)
		require.Len(t, lines, 4)
		assert.Equal(t,
			"cuda:0    Reference GPU  24576 MiB  error: failed to open the gpu: out of memory",
			lines[0])
		// What the device hasher says when a node is not the one the CPU hashes.
		assert.Regexp(t,
			`^cuda:1    Ref                       error: gpu hashed node 0 at height 11 to `+
				`[0-9a-f]{80}, cpu to [0-9a-f]{80}$`, lines[1])
		assert.Equal(t, "opencl:0  Reference CL    8192 MiB  ok", lines[2])
		assert.Equal(t, "no metal gpu: no metal here", lines[3])

		assert.EqualValues(t, 2, f.counts.opened.Load(), "cuda:0 did not open")
		f.counts.requireAllClosedOnce(t)
	})

	t.Run("cancelled while hashing", func(t *testing.T) {
		f := newDevicesFixture()

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		f.cuda[0].beforeTree = cancel

		res := runWithProviders(ctx, f.providers, "devices", "--selftest")

		assert.Equal(t, 1, res.code)
		assert.Equal(t, "context canceled\n", res.stderr)
		assert.Empty(t, res.stdout, "a stopped test is neither ok nor an error")
		assert.EqualValues(t, 1, f.counts.opened.Load(), "no device is opened after the stop")
		f.counts.requireAllClosedOnce(t)
	})
}

func TestSelftestKey(t *testing.T) {
	log, _ := logrustest.NewNullLogger()

	test, err := newSelftest(t.Context())
	require.NoError(t, err)

	assert.NotEqual(t, [32]byte{}, test.seed)
	assert.NotEqual(t, vrf.Value{}, test.key.Root)
	assert.Len(t, test.key.Cache, vrf.CacheSize(selftestSlots))
	assert.NotEqual(t, xmss.Key{}.PublicKey, test.xmss.PublicKey)

	// The four whole cache nodes of the leanXMSS key are hashed on the device.
	_, whole := xmss.WholeNodes(selftestLeaves)
	_, all := xmss.CacheNodes(selftestLeaves)
	assert.Equal(t, 4, whole)
	assert.Equal(t, 4, all)

	// The cached layer of the key is above the subtrees every backend defaults to, so
	// that a selftest runs the subtree and the reduce kernel, and its last node is one
	// the CPU hashes.
	assert.Equal(t, gpu.MinSubtreeHeight+1, vrf.LayerHeight(selftestSlots))

	// The reference worker hashes the same key for the subtree height the backends
	// default to, and for one as high as the layer.
	for _, height := range []int{gpu.MinSubtreeHeight, gpu.MinSubtreeHeight + 1} {
		counts := &deviceCounts{}
		device := newCountingDevice(counts, gpu.Info{Backend: gpu.BackendCUDA, Name: "reference"})
		device.defaultHeight = height

		require.NoError(t, test.run(t.Context(), log, device), "height %d", height)
		assert.EqualValues(t, 1, counts.opened.Load())
		assert.EqualValues(t, 1, counts.trees.Load(), "the device hashed the key")
		assert.EqualValues(t, 1, counts.xmssJobs.Load(), "the device hashed the leanXMSS key")
		counts.requireAllClosedOnce(t)
	}

	_, err = newSelftest(cancelledContext(t))
	require.ErrorIs(t, err, context.Canceled)
}

func TestSortedBackends(t *testing.T) {
	errNo := errors.New("no")

	assert.Empty(t, sortedBackends(nil))
	assert.Equal(t,
		[]gpu.Backend{gpu.BackendMetal, gpu.BackendOpenCL, "a", "z"},
		sortedBackends(map[gpu.Backend]error{
			"z": errNo, gpu.BackendOpenCL: errNo, "a": errNo, gpu.BackendMetal: errNo,
		}))
}

func TestDevicesFlags(t *testing.T) {
	cmd := findCommand(t, "devices")

	assert.Equal(t, "devices", cmd.Use)
	assert.Equal(t, "List the GPUs pq-keys can hash keys on, by the names its --gpu flag "+
		"takes, and the GPU backends that cannot be used.", cmd.Short)
	assert.Equal(t, map[string]flagSpec{
		"selftest": {
			"false",
			"Open every GPU and hash a small VRF key and a small leanXMSS key on it, which are " +
				"checked against the cpu.",
		},
	}, localFlags(cmd))
}
