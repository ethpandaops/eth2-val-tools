//go:build !((linux || windows || darwin) && (amd64 || arm64))

// Package opencl is the OpenCL backend of the VRF tree hasher. This build has none: the
// backend needs linux, windows or macOS on amd64 or arm64.
package opencl

import (
	"context"
	"errors"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one: a 318 MiB
// tree buffer for the key over all slots.
const DefaultSubtreeHeight = 10

// Environment variables of the backend.
const (
	// EnvDarwin enables the backend on macOS, where it is off because Apple's OpenCL is
	// deprecated and Metal is the backend.
	EnvDarwin = "ETH2_VAL_TOOLS_OPENCL_DARWIN"
	// EnvCPU makes the backend list CPU devices too (tests with pocl).
	EnvCPU = "ETH2_VAL_TOOLS_OPENCL_CPU"
)

// errUnsupported is why the backend is not available in this build.
var errUnsupported = errors.New("opencl needs a linux, windows or macOS build on amd64 or arm64")

type provider struct{}

var _ gpu.Provider = (*provider)(nil)

// NewProvider returns the provider of the OpenCL devices. In this build it is never
// available.
func NewProvider(_ logrus.FieldLogger) gpu.Provider {
	return &provider{}
}

// Backend implements gpu.Provider.
func (*provider) Backend() gpu.Backend {
	return gpu.BackendOpenCL
}

// Available implements gpu.Provider.
func (*provider) Available() error {
	return errUnsupported
}

// Devices implements gpu.Provider.
func (*provider) Devices(_ context.Context) ([]gpu.Device, error) {
	return nil, errUnsupported
}
