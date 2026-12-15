//go:build !((linux || windows || darwin) && (amd64 || arm64))

package opencl

import (
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

func TestStubProvider(t *testing.T) {
	provider := NewProvider(logrus.New())

	require.Equal(t, gpu.BackendOpenCL, provider.Backend())
	require.EqualError(t, provider.Available(),
		"opencl needs a linux, windows or macOS build on amd64 or arm64")

	devices, err := provider.Devices(t.Context())
	require.ErrorIs(t, err, errUnsupported)
	require.Empty(t, devices)

	require.Equal(t, 10, DefaultSubtreeHeight)
	require.Equal(t, "ETH2_VAL_TOOLS_OPENCL_DARWIN", EnvDarwin)
	require.Equal(t, "ETH2_VAL_TOOLS_OPENCL_CPU", EnvCPU)
}
