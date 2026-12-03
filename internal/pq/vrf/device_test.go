package vrf_test

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

var testInfo = gpu.Info{Backend: gpu.BackendCUDA, Index: 1, Name: "Test GPU", Vendor: "NVIDIA"}

// faultyWorker is a worker with a defect: it changes the result of the worker it
// wraps the way a broken kernel or a bit flip in GPU memory would.
type faultyWorker struct {
	gpu.Worker
	corrupt func(result *gpu.TreeResult) (*gpu.TreeResult, error)
}

func (w *faultyWorker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	result, err := w.Worker.HashTree(ctx, job)
	if err != nil {
		return nil, err
	}

	return w.corrupt(result)
}

func TestDeviceHasher(t *testing.T) {
	ctx := t.Context()
	seed := bytes32(t, seedB)

	tests := []struct {
		name          string
		subtreeHeight int
		depth         int
	}{
		{"one level above the subtrees", 4, 5},
		{"small subtrees", 1, 9},
		{"default layout", 6, 12},
		{"the subtree is the tree", 8, 8},
		{"tall subtrees", 10, 12},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			hasher := vrf.NewDeviceHasher(gputest.NewReferenceWorker(testInfo, tt.subtreeHeight))

			state, err := hasher.TreeState(ctx, seed, tt.depth)
			require.NoError(t, err)

			want, err := vrf.ComputeState(ctx, seed, tt.depth)
			require.NoError(t, err)
			assert.Equal(t, want, state)
			assert.Len(t, state.Record(), vrf.StateRecordSize(tt.depth))

			require.NoError(t, hasher.Close())
		})
	}
}

func TestDeviceHasherProperties(t *testing.T) {
	worker := gputest.NewReferenceWorker(testInfo, 4)
	hasher := vrf.NewDeviceHasher(worker)

	assert.Equal(t, "cuda:1 (Test GPU)", hasher.Name())
	assert.False(t, hasher.UsesCPU())

	// Close closes the worker.
	require.NoError(t, hasher.Close())

	_, err := worker.HashTree(t.Context(), gpu.TreeJob{
		Prefix: vrf.KernelPrefix(bytes32(t, seedB)),
		Depth:  8,
	})
	require.Error(t, err)
}

func TestDeviceHasherRejects(t *testing.T) {
	const (
		subtreeHeight = 4
		depth         = 8
	)

	errDevice := errors.New("the gpu fell off the bus")

	tests := []struct {
		name    string
		depth   int
		corrupt func(result *gpu.TreeResult) (*gpu.TreeResult, error)
		wantErr string
		wantIs  error
	}{
		{
			name: "wrong first subtree",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.FirstSubtree[0] ^= 1

				return result, nil
			},
			wantErr: "gpu hashed the first subtree to ",
		},
		{
			name: "wrong root",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Root[31] ^= 0x80

				return result, nil
			},
			wantErr: "gpu hashed the tree to ",
		},
		{
			name: "wrong sibling",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Siblings[2][7] ^= 1

				return result, nil
			},
			wantErr: ", its siblings give ",
		},
		{
			name: "too few siblings",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Siblings = result.Siblings[:len(result.Siblings)-1]

				return result, nil
			},
			wantErr: "gpu returned 3 siblings, want 4",
		},
		{
			name: "too many siblings",
			corrupt: func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
				result.Siblings = append(result.Siblings, result.Root)

				return result, nil
			},
			wantErr: "gpu returned 5 siblings, want 4",
		},
		{
			name: "no result",
			corrupt: func(*gpu.TreeResult) (*gpu.TreeResult, error) {
				return nil, nil
			},
			wantErr: "gpu returned no result",
		},
		{
			name: "worker error",
			corrupt: func(*gpu.TreeResult) (*gpu.TreeResult, error) {
				return nil, errDevice
			},
			wantErr: "the gpu fell off the bus",
			wantIs:  errDevice,
		},
		{
			name:    "tree below the subtree height",
			depth:   subtreeHeight - 1,
			wantErr: "invalid gpu subtree height 4",
		},
		{
			name:    "tree deeper than a VRF tree",
			depth:   vrf.TreeDepth + 1,
			wantErr: "invalid VRF tree depth 32",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.depth == 0 {
				tt.depth = depth
			}

			if tt.corrupt == nil {
				tt.corrupt = func(result *gpu.TreeResult) (*gpu.TreeResult, error) {
					return result, nil
				}
			}

			hasher := vrf.NewDeviceHasher(&faultyWorker{
				Worker:  gputest.NewReferenceWorker(testInfo, subtreeHeight),
				corrupt: tt.corrupt,
			})

			state, err := hasher.TreeState(t.Context(), bytes32(t, seedB), tt.depth)
			require.ErrorContains(t, err, tt.wantErr)
			assert.Equal(t, vrf.State{}, state)

			if tt.wantIs != nil {
				assert.ErrorIs(t, err, tt.wantIs)
			}

			require.NoError(t, hasher.Close())
		})
	}
}

func TestDeviceHasherCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	hasher := vrf.NewDeviceHasher(gputest.NewReferenceWorker(testInfo, 4))

	_, err := hasher.TreeState(ctx, bytes32(t, seedB), 8)
	require.ErrorIs(t, err, context.Canceled)
	require.NoError(t, hasher.Close())
}
