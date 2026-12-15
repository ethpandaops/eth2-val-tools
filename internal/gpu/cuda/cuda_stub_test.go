//go:build !((linux || windows) && (amd64 || arm64))

package cuda

import (
	"io"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

func TestStubProvider(t *testing.T) {
	const reason = "cuda needs a linux or windows build on amd64 or arm64"

	log := logrus.New()
	log.SetOutput(io.Discard)

	provider := NewProvider(log)
	require.Equal(t, gpu.BackendCUDA, provider.Backend())
	require.EqualError(t, provider.Available(), reason)

	devices, err := provider.Devices(t.Context())
	require.EqualError(t, err, reason)
	require.Empty(t, devices)

	// The registry reports the backend as unavailable, with the reason.
	listed, unavailable := gpu.NewRegistry(log, provider).List(t.Context())
	require.Empty(t, listed)
	require.EqualError(t, unavailable[gpu.BackendCUDA], reason)

	_, err = gpu.NewRegistry(log, provider).Resolve(t.Context(), "cuda")
	require.ErrorContains(t, err, reason)

	require.Equal(t, 10, DefaultSubtreeHeight)
}
