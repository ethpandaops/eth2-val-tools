//go:build !(darwin && cgo)

package metal

import (
	"context"
	"errors"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one: a
// 318 MiB tree buffer for the key over all slots.
const DefaultSubtreeHeight = 10

// errUnsupported is why this build has no Metal backend.
var errUnsupported = errors.New("metal needs a macOS build with cgo")

type provider struct{}

var _ gpu.Provider = (*provider)(nil)

// NewProvider returns a provider that reports Metal as unavailable: the backend only
// exists in macOS builds with cgo.
func NewProvider(_ logrus.FieldLogger) gpu.Provider {
	return &provider{}
}

// Backend implements gpu.Provider.
func (*provider) Backend() gpu.Backend {
	return gpu.BackendMetal
}

// Available implements gpu.Provider.
func (*provider) Available() error {
	return errUnsupported
}

// Devices implements gpu.Provider.
func (*provider) Devices(context.Context) ([]gpu.Device, error) {
	return nil, errUnsupported
}
