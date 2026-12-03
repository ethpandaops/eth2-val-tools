package cli

import (
	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/cuda"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/metal"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/opencl"
)

// newRegistry creates the registry of the GPU backends of this build. The order is
// the order of the devices command and the preference of --gpu auto: Metal first, as
// in the old tool, and OpenCL last, so that an NVIDIA GPU is used through CUDA.
func newRegistry(log logrus.FieldLogger) gpu.Registry {
	return gpu.NewRegistry(log,
		metal.NewProvider(log),
		cuda.NewProvider(log),
		opencl.NewProvider(log),
	)
}

// backendOrder is the order of the backends in newRegistry, for output that lists
// backends without their providers.
func backendOrder() []gpu.Backend {
	return []gpu.Backend{gpu.BackendMetal, gpu.BackendCUDA, gpu.BackendOpenCL}
}
