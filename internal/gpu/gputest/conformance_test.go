package gputest_test

import (
	"testing"

	logtest "github.com/sirupsen/logrus/hooks/test"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
)

func TestRunConformance(t *testing.T) {
	info := gpu.Info{Backend: gpu.BackendCUDA, Index: 0, Name: "Reference"}

	t.Run("reference worker", func(t *testing.T) {
		gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
			return gputest.NewReferenceWorker(info, subtreeHeight), nil
		})
	})

	t.Run("reference device", func(t *testing.T) {
		log, _ := logtest.NewNullLogger()

		gputest.RunConformance(t, func(subtreeHeight int) (gpu.Worker, error) {
			return gputest.NewReferenceDevice(info).
				Open(t.Context(), log, gpu.Options{SubtreeHeight: subtreeHeight})
		})
	})
}
