//go:build !(darwin && cgo)

package metal

import (
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

func TestStubProvider(t *testing.T) {
	provider := NewProvider(logrus.New())
	require.NotNil(t, provider)

	require.Equal(t, gpu.BackendMetal, provider.Backend())
	require.EqualError(t, provider.Available(), "metal needs a macOS build with cgo")

	devices, err := provider.Devices(t.Context())
	require.EqualError(t, err, "metal needs a macOS build with cgo")
	require.Empty(t, devices)
}

func TestStubDefaultSubtreeHeight(t *testing.T) {
	require.Equal(t, 10, DefaultSubtreeHeight)
}

// The registry treats the stub as an unavailable backend: it lists no device, gives
// the reason, and fails a selector that names the backend with that reason.
func TestStubInRegistry(t *testing.T) {
	registry := gpu.NewRegistry(logrus.New(), NewProvider(logrus.New()))

	devices, unavailable := registry.List(t.Context())
	require.Empty(t, devices)
	require.Len(t, unavailable, 1)
	require.EqualError(t, unavailable[gpu.BackendMetal], "metal needs a macOS build with cgo")

	tests := []struct {
		name     string
		selector string
		wantErr  string
	}{
		{name: "off", selector: "off"},
		{name: "auto", selector: "auto"},
		{name: "all", selector: "all"},
		{name: "backend", selector: "metal", wantErr: "no metal gpu: metal needs a macOS build with cgo"},
		{name: "device", selector: "metal:0", wantErr: "no metal gpu: metal needs a macOS build with cgo"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			devices, err := registry.Resolve(t.Context(), test.selector)
			if test.wantErr != "" {
				require.EqualError(t, err, test.wantErr)

				return
			}

			require.NoError(t, err)
			require.Empty(t, devices)
		})
	}
}
