package gpu_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

func TestInfoID(t *testing.T) {
	tests := []struct {
		name string
		info gpu.Info
		want string
	}{
		{"cuda", gpu.Info{Backend: gpu.BackendCUDA, Index: 0, Name: "RTX"}, "cuda:0"},
		{"metal", gpu.Info{Backend: gpu.BackendMetal, Index: 1}, "metal:1"},
		{"opencl", gpu.Info{Backend: gpu.BackendOpenCL, Index: 12}, "opencl:12"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.info.ID())
		})
	}
}

func TestValidateSubtreeHeight(t *testing.T) {
	tests := []struct {
		name    string
		height  int
		depth   int
		wantErr string
	}{
		{name: "smallest", height: 1, depth: 1},
		{name: "typical", height: 6, depth: 31},
		{name: "largest", height: gpu.MaxSubtreeHeight, depth: 31},
		{name: "whole tree", height: 8, depth: 8},
		{name: "zero", height: 0, depth: 31, wantErr: "invalid gpu subtree height 0: must be between 1 and 16"},
		{name: "negative", height: -1, depth: 31, wantErr: "invalid gpu subtree height -1"},
		{name: "above the kernel stack", height: 17, depth: 31, wantErr: "must be between 1 and 16"},
		{name: "above the tree", height: 9, depth: 8, wantErr: "must be between 1 and 8"},
		{name: "no tree", height: 1, depth: 0, wantErr: "invalid tree depth 0"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := gpu.ValidateSubtreeHeight(tt.height, tt.depth)
			if tt.wantErr == "" {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}
