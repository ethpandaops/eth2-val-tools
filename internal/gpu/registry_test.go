package gpu_test

import (
	"context"
	"errors"
	"testing"

	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
)

var (
	errNoMetal  = errors.New("metal needs a macOS build with cgo")
	errNoDriver = errors.New("no nvidia driver: libcuda.so.1 not found")
	errBroken   = errors.New("the driver crashed")
)

// brokenProvider is an available backend whose device enumeration fails.
type brokenProvider struct {
	backend gpu.Backend
}

func (p brokenProvider) Backend() gpu.Backend { return p.backend }

func (brokenProvider) Available() error { return nil }

func (brokenProvider) Devices(context.Context) ([]gpu.Device, error) { return nil, errBroken }

func device(backend gpu.Backend, index int, vendor string) gpu.Device {
	return gputest.NewReferenceDevice(gpu.Info{
		Backend: backend,
		Index:   index,
		Name:    vendor + " gpu",
		Vendor:  vendor,
		Memory:  1 << 30,
	})
}

func metalUnavailable() gpu.Provider {
	return gputest.NewReferenceProvider(gpu.BackendMetal, errNoMetal)
}

func cudaProvider(devices int) gpu.Provider {
	list := make([]gpu.Device, 0, devices)
	for i := range devices {
		list = append(list, device(gpu.BackendCUDA, i, "NVIDIA"))
	}

	return gputest.NewReferenceProvider(gpu.BackendCUDA, nil, list...)
}

func openclProvider() gpu.Provider {
	return gputest.NewReferenceProvider(gpu.BackendOpenCL, nil,
		device(gpu.BackendOpenCL, 0, "NVIDIA Corporation"),
		device(gpu.BackendOpenCL, 1, "Advanced Micro Devices, Inc."),
		device(gpu.BackendOpenCL, 2, "Intel(R) Corporation"),
	)
}

func ids(devices []gpu.Device) []string {
	out := make([]string, 0, len(devices))
	for _, d := range devices {
		out = append(out, d.Info().ID())
	}

	return out
}

func messages(hook *logtest.Hook, level logrus.Level) []string {
	entries := hook.AllEntries()
	out := make([]string, 0, len(entries))

	for _, entry := range entries {
		if entry.Level == level {
			out = append(out, entry.Message)
		}
	}

	return out
}

func TestRegistryResolve(t *testing.T) {
	standard := []gpu.Provider{metalUnavailable(), cudaProvider(2), openclProvider()}

	tests := []struct {
		name      string
		providers []gpu.Provider
		selector  string
		want      []string
		wantInfo  []string
	}{
		{
			name:      "off",
			providers: standard,
			selector:  "off",
			want:      []string{},
		},
		{
			name:      "auto skips an unavailable first backend",
			providers: standard,
			selector:  "auto",
			want:      []string{"cuda:0", "cuda:1"},
			wantInfo:  []string{"no metal gpu: metal needs a macOS build with cgo"},
		},
		{
			name: "auto skips a backend without devices",
			providers: []gpu.Provider{
				metalUnavailable(), cudaProvider(0), openclProvider(),
			},
			selector: "auto",
			want:     []string{"opencl:0", "opencl:1", "opencl:2"},
			wantInfo: []string{
				"no metal gpu: metal needs a macOS build with cgo",
				"no cuda gpu: no device found",
			},
		},
		{
			name: "auto skips a backend that fails to list its devices",
			providers: []gpu.Provider{
				brokenProvider{gpu.BackendCUDA}, openclProvider(),
			},
			selector: "auto",
			want:     []string{"opencl:0", "opencl:1", "opencl:2"},
			wantInfo: []string{"no cuda gpu: failed to list the devices: the driver crashed"},
		},
		{
			name: "auto without any gpu",
			providers: []gpu.Provider{
				metalUnavailable(),
				gputest.NewReferenceProvider(gpu.BackendCUDA, errNoDriver),
			},
			selector: "auto",
			want:     []string{},
			wantInfo: []string{
				"no metal gpu: metal needs a macOS build with cgo",
				"no cuda gpu: no nvidia driver: libcuda.so.1 not found",
			},
		},
		{
			name:      "auto without providers",
			providers: nil,
			selector:  "auto",
			want:      []string{},
		},
		{
			name:      "all leaves out nvidia under opencl when cuda has devices",
			providers: standard,
			selector:  "all",
			want:      []string{"cuda:0", "cuda:1", "opencl:1", "opencl:2"},
			wantInfo:  []string{"no metal gpu: metal needs a macOS build with cgo"},
		},
		{
			name:      "all leaves out nvidia under opencl whatever the provider order",
			providers: []gpu.Provider{openclProvider(), cudaProvider(1)},
			selector:  "all",
			want:      []string{"opencl:1", "opencl:2", "cuda:0"},
		},
		{
			name:      "all keeps nvidia under opencl when cuda has no device",
			providers: []gpu.Provider{cudaProvider(0), openclProvider()},
			selector:  "all",
			want:      []string{"opencl:0", "opencl:1", "opencl:2"},
		},
		{
			name: "all keeps nvidia under opencl when cuda is unavailable",
			providers: []gpu.Provider{
				gputest.NewReferenceProvider(gpu.BackendCUDA, errNoDriver), openclProvider(),
			},
			selector: "all",
			want:     []string{"opencl:0", "opencl:1", "opencl:2"},
			wantInfo: []string{"no cuda gpu: no nvidia driver: libcuda.so.1 not found"},
		},
		{
			name:      "all without any gpu",
			providers: []gpu.Provider{metalUnavailable(), cudaProvider(0)},
			selector:  "all",
			want:      []string{},
			wantInfo:  []string{"no metal gpu: metal needs a macOS build with cgo"},
		},
		{
			name:      "backend",
			providers: standard,
			selector:  "cuda",
			want:      []string{"cuda:0", "cuda:1"},
		},
		{
			name:      "opencl backend keeps its nvidia device",
			providers: standard,
			selector:  "opencl",
			want:      []string{"opencl:0", "opencl:1", "opencl:2"},
		},
		{
			name:      "one device",
			providers: standard,
			selector:  "cuda:1",
			want:      []string{"cuda:1"},
		},
		{
			name:      "nvidia device under opencl by index",
			providers: standard,
			selector:  "opencl:0",
			want:      []string{"opencl:0"},
		},
		{
			name:      "list keeps the order",
			providers: standard,
			selector:  "opencl:2,cuda:1,cuda:0",
			want:      []string{"opencl:2", "cuda:1", "cuda:0"},
		},
		{
			name:      "whitespace and case",
			providers: standard,
			selector:  "  CUDA:0 ,\topencl:1 ",
			want:      []string{"cuda:0", "opencl:1"},
		},
		{
			name:      "duplicate devices",
			providers: standard,
			selector:  "cuda:1,cuda:0,cuda:1",
			want:      []string{"cuda:1", "cuda:0"},
		},
		{
			name:      "device then its backend",
			providers: standard,
			selector:  "cuda:1,cuda",
			want:      []string{"cuda:1", "cuda:0"},
		},
		{
			name:      "all plus the device it leaves out",
			providers: standard,
			selector:  "all,opencl:0,cuda",
			want:      []string{"cuda:0", "cuda:1", "opencl:1", "opencl:2", "opencl:0"},
			wantInfo:  []string{"no metal gpu: metal needs a macOS build with cgo"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			log, hook := logtest.NewNullLogger()
			registry := gpu.NewRegistry(log, tt.providers...)

			devices, err := registry.Resolve(t.Context(), tt.selector)
			require.NoError(t, err)
			assert.Equal(t, tt.want, ids(devices))
			assert.Equal(t, tt.wantInfo, nilIfEmpty(messages(hook, logrus.InfoLevel)))

			for _, entry := range hook.AllEntries() {
				assert.Equal(t, "gpu", entry.Data["package"])
			}
		})
	}
}

func nilIfEmpty(s []string) []string {
	if len(s) == 0 {
		return nil
	}

	return s
}

func TestRegistryResolveErrors(t *testing.T) {
	providers := []gpu.Provider{
		metalUnavailable(),
		cudaProvider(2),
		gputest.NewReferenceProvider(gpu.BackendOpenCL, nil),
	}

	tests := []struct {
		name      string
		providers []gpu.Provider
		selector  string
		wantErr   string
		wantIs    error
	}{
		{name: "unknown backend", selector: "vulkan", wantErr: `unknown gpu "vulkan"`},
		{name: "unknown backend of a device", selector: "vulkan:0", wantErr: `unknown gpu "vulkan:0"`},
		{name: "empty", selector: "", wantErr: `unknown gpu ""`},
		{name: "empty term", selector: "cuda:0,", wantErr: `unknown gpu ""`},
		{
			name:     "backend not registered",
			selector: "cuda", providers: []gpu.Provider{metalUnavailable()},
			wantErr: `unknown gpu "cuda"`,
		},
		{
			name:     "unavailable backend",
			selector: "metal",
			wantErr:  "no metal gpu: metal needs a macOS build with cgo",
			wantIs:   errNoMetal,
		},
		{
			name:     "device of an unavailable backend",
			selector: "metal:0",
			wantErr:  "no metal gpu: metal needs a macOS build with cgo",
			wantIs:   errNoMetal,
		},
		{name: "backend without devices", selector: "opencl", wantErr: "no opencl gpu: no device found"},
		{name: "device of a backend without devices", selector: "opencl:0", wantErr: "no opencl gpu: no device found"},
		{
			name:     "backend that fails to list its devices",
			selector: "cuda", providers: []gpu.Provider{brokenProvider{gpu.BackendCUDA}},
			wantErr: "no cuda gpu: failed to list the devices: the driver crashed",
			wantIs:  errBroken,
		},
		{name: "index out of range", selector: "cuda:2", wantErr: "no gpu cuda:2: cuda has 2 device(s)"},
		{name: "index not a number", selector: "cuda:x", wantErr: `invalid gpu "cuda:x"`},
		{name: "index missing", selector: "cuda:", wantErr: `invalid gpu "cuda:"`},
		{name: "negative index", selector: "cuda:-1", wantErr: `invalid gpu "cuda:-1"`},
		{name: "off with a device", selector: "off,cuda:0", wantErr: `gpu "off" cannot be combined with other gpus`},
		{name: "device with off", selector: "cuda:0, off", wantErr: `gpu "off" cannot be combined with other gpus`},
		{name: "auto with a backend", selector: "auto,cuda", wantErr: `gpu "auto" cannot be combined with other gpus`},
		{name: "off twice", selector: "off,off", wantErr: `gpu "off" cannot be combined with other gpus`},
		{name: "valid then invalid", selector: "cuda:0,cuda:7", wantErr: "no gpu cuda:7"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.providers == nil {
				tt.providers = providers
			}

			log, _ := logtest.NewNullLogger()

			devices, err := gpu.NewRegistry(log, tt.providers...).Resolve(t.Context(), tt.selector)
			require.ErrorContains(t, err, tt.wantErr)
			assert.Nil(t, devices)

			if tt.wantIs != nil {
				assert.ErrorIs(t, err, tt.wantIs)
			}
		})
	}
}

func TestRegistryList(t *testing.T) {
	log, _ := logtest.NewNullLogger()
	registry := gpu.NewRegistry(log,
		metalUnavailable(),
		cudaProvider(2),
		brokenProvider{gpu.Backend("vulkan")},
		openclProvider(),
	)

	devices, unavailable := registry.List(t.Context())

	// A listing shows every device, also the GPUs reachable through two backends.
	assert.Equal(t,
		[]string{"cuda:0", "cuda:1", "opencl:0", "opencl:1", "opencl:2"}, ids(devices))
	require.Len(t, unavailable, 2)
	require.ErrorIs(t, unavailable[gpu.BackendMetal], errNoMetal)
	require.ErrorIs(t, unavailable[gpu.Backend("vulkan")], errBroken)

	devices, unavailable = gpu.NewRegistry(log).List(t.Context())
	assert.Empty(t, devices)
	assert.Empty(t, unavailable)
}

func TestRegistryResolvedDevicesOpen(t *testing.T) {
	log, _ := logtest.NewNullLogger()
	registry := gpu.NewRegistry(log, cudaProvider(1))

	devices, err := registry.Resolve(t.Context(), "cuda:0")
	require.NoError(t, err)
	require.Len(t, devices, 1)

	worker, err := devices[0].Open(t.Context(), log, gpu.Options{SubtreeHeight: 13})
	require.NoError(t, err)
	assert.Equal(t, "cuda:0", worker.Info().ID())
	assert.Equal(t, 13, worker.SubtreeHeight())
	require.NoError(t, worker.Close())
}
