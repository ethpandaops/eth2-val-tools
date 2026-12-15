//go:build !((linux || windows) && (amd64 || arm64))

// Package cuda is the NVIDIA backend of the VRF tree hasher. The NVIDIA driver exists
// for Linux and Windows on amd64 and arm64 only: this build has a provider that says
// so and lists no device.
package cuda

import (
	"context"
	"errors"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one.
const DefaultSubtreeHeight = 10

// errUnsupported is why the backend cannot be used in this build.
var errUnsupported = errors.New("cuda needs a linux or windows build on amd64 or arm64")

type provider struct{}

var _ gpu.Provider = (*provider)(nil)

// NewProvider returns the CUDA provider of a build without CUDA support: it is never
// available.
func NewProvider(_ logrus.FieldLogger) gpu.Provider {
	return &provider{}
}

// Backend implements gpu.Provider.
func (*provider) Backend() gpu.Backend {
	return gpu.BackendCUDA
}

// Available implements gpu.Provider.
func (*provider) Available() error {
	return errUnsupported
}

// Devices implements gpu.Provider.
func (*provider) Devices(_ context.Context) ([]gpu.Device, error) {
	return nil, errUnsupported
}
