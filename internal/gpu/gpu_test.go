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
		wantErr string
	}{
		{name: "smallest", height: gpu.MinSubtreeHeight},
		{name: "typical", height: 12},
		{name: "largest", height: gpu.MaxSubtreeHeight},
		{name: "zero", height: 0, wantErr: "invalid gpu subtree height 0: must be between 10 and 16"},
		{name: "negative", height: -1, wantErr: "invalid gpu subtree height -1"},
		{name: "less than a secret batch", height: 9, wantErr: "must be between 10 and 16"},
		{name: "above the kernel stack", height: 17, wantErr: "must be between 10 and 16"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := gpu.ValidateSubtreeHeight(tt.height)
			if tt.wantErr == "" {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestNewLayout(t *testing.T) {
	tests := []struct {
		name          string
		job           gpu.TreeJob
		subtreeHeight int
		want          gpu.Layout
		wantNodes     uint64
		wantParts     []gpu.Part
	}{
		{
			name:          "the subtrees are the nodes",
			job:           gpu.TreeJob{Height: 10, First: 7, Count: 3},
			subtreeHeight: 10,
			want: gpu.Layout{
				SubtreeHeight: 10, FirstSubtree: 7, Offsets: []uint64{0}, Count: 3,
			},
			wantNodes: 3,
			wantParts: []gpu.Part{{Base: 0, Count: 1}, {Base: 1, Count: 1}, {Base: 2, Count: 1}},
		},
		{
			name:          "two levels above the subtrees",
			job:           gpu.TreeJob{Height: 13, First: 5, Count: 3},
			subtreeHeight: 11,
			want: gpu.Layout{
				SubtreeHeight: 11, FirstSubtree: 20, Offsets: []uint64{0, 12, 18}, Count: 3,
			},
			wantNodes: 21,
			wantParts: []gpu.Part{
				{Base: 0, Count: 3}, {Base: 3, Count: 3}, {Base: 6, Count: 3}, {Base: 9, Count: 3},
			},
		},
		{
			name:          "the key over all slots",
			job:           gpu.TreeJob{Height: 16, Count: 1 << 16},
			subtreeHeight: 10,
			want: gpu.Layout{
				SubtreeHeight: 10,
				Offsets:       []uint64{0, 1 << 22, 3 << 21, 7 << 20, 15 << 19, 31 << 18, 63 << 17},
				Count:         1 << 16,
			},
			wantNodes: 127 << 16,
			wantParts: []gpu.Part{
				{Base: 0, Count: 1 << 20}, {Base: 1 << 20, Count: 1 << 20},
				{Base: 2 << 20, Count: 1 << 20}, {Base: 3 << 20, Count: 1 << 20},
			},
		},
		{
			name:          "the last node of the tree",
			job:           gpu.TreeJob{Height: 16, First: 1<<16 - 1, Count: 1},
			subtreeHeight: 16,
			want: gpu.Layout{
				SubtreeHeight: 16, FirstSubtree: 1<<16 - 1, Offsets: []uint64{0}, Count: 1,
			},
			wantNodes: 1,
			wantParts: []gpu.Part{{Base: 0, Count: 1}},
		},
		{
			name:          "the root",
			job:           gpu.TreeJob{Height: 32, Count: 1},
			subtreeHeight: 16,
			want: gpu.Layout{
				SubtreeHeight: 16,
				Offsets: []uint64{
					0, 1 << 16, 3 << 15, 7 << 14, 15 << 13, 31 << 12, 63 << 11, 127 << 10,
					255 << 9, 511 << 8, 1023 << 7, 2047 << 6, 4095 << 5, 8191 << 4, 16383 << 3,
					32767 << 2, 65535 << 1,
				},
				Count: 1,
			},
			wantNodes: 1<<17 - 1,
			wantParts: []gpu.Part{
				{Base: 0, Count: 1 << 14}, {Base: 1 << 14, Count: 1 << 14},
				{Base: 2 << 14, Count: 1 << 14}, {Base: 3 << 14, Count: 1 << 14},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layout, err := gpu.NewLayout(tt.job, tt.subtreeHeight)
			require.NoError(t, err)
			assert.Equal(t, tt.want, layout)
			assert.Equal(t, tt.wantNodes, layout.Nodes())
			assert.Equal(t, tt.wantParts, layout.Parts(4, 1))
			assert.Equal(t, tt.job.Height-tt.subtreeHeight, layout.Top())

			// The levels follow each other without a gap, each half the one below.
			end := uint64(0)

			for k := range layout.Top() + 1 {
				offset, count := layout.Level(k)
				assert.Equal(t, end, offset, "level %d", k)
				assert.Equal(t, layout.Subtrees()>>k, count, "level %d", k)

				end = offset + count
			}

			assert.Equal(t, layout.Nodes(), end)
		})
	}
}

func TestLayoutParts(t *testing.T) {
	layout := func(subtrees int) gpu.Layout {
		l, err := gpu.NewLayout(gpu.TreeJob{Height: 10, Count: subtrees}, 10)
		require.NoError(t, err)

		return l
	}

	tests := []struct {
		name     string
		subtrees int
		parts    int
		minSize  uint64
		want     []gpu.Part
	}{
		{"one subtree", 1, 16, gpu.MinPartSubtrees, []gpu.Part{{Base: 0, Count: 1}}},
		{"less than the smallest part", 1000, 16, gpu.MinPartSubtrees, []gpu.Part{{Base: 0, Count: 1000}}},
		{"less than two parts", 2*gpu.MinPartSubtrees - 1, 16, gpu.MinPartSubtrees,
			[]gpu.Part{{Base: 0, Count: 2*gpu.MinPartSubtrees - 1}}},
		{"two parts", 2 * gpu.MinPartSubtrees, 16, gpu.MinPartSubtrees, []gpu.Part{
			{Base: 0, Count: gpu.MinPartSubtrees},
			{Base: gpu.MinPartSubtrees, Count: gpu.MinPartSubtrees},
		}},
		{"parts of unequal size", 10, 3, 2, []gpu.Part{
			{Base: 0, Count: 4}, {Base: 4, Count: 4}, {Base: 8, Count: 2},
		}},
		{"no smallest part", 3, 2, 0, []gpu.Part{{Base: 0, Count: 2}, {Base: 2, Count: 1}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, layout(tt.subtrees).Parts(tt.parts, tt.minSize))
		})
	}

	// The key over all slots is split into all its parts.
	all := layout(1<<22).Parts(16, gpu.MinPartSubtrees)
	require.Len(t, all, 16)

	for i, part := range all {
		assert.Equal(t, gpu.Part{Base: uint32(i) << 18, Count: 1 << 18}, part)
	}
}

func TestNewLayoutRejects(t *testing.T) {
	tests := []struct {
		name          string
		job           gpu.TreeJob
		subtreeHeight int
		wantErr       string
	}{
		{"subtree height", gpu.TreeJob{Height: 12, Count: 1}, 9, "invalid gpu subtree height 9"},
		{"layer below the subtrees", gpu.TreeJob{Height: 11, Count: 1}, 12,
			"invalid layer height 11: must be between the subtree height 12 and 32"},
		{"layer above the tree", gpu.TreeJob{Height: 33, Count: 1}, 12, "invalid layer height 33"},
		{"no nodes", gpu.TreeJob{Height: 12}, 12,
			"invalid nodes: 0 from node 0 on, the layer at height 12 has 1048576"},
		{"negative count", gpu.TreeJob{Height: 12, Count: -2}, 12, "invalid nodes: -2 from node 0"},
		{"first node past the layer", gpu.TreeJob{Height: 12, First: 1 << 20, Count: 1}, 12,
			"invalid nodes: 1 from node 1048576 on"},
		{"nodes past the layer", gpu.TreeJob{Height: 32, Count: 2}, 16,
			"invalid nodes: 2 from node 0 on, the layer at height 32 has 1"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := gpu.NewLayout(tt.job, tt.subtreeHeight)
			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestNodesFromDevice(t *testing.T) {
	lanes := []uint64{
		0x0807060504030201, 0x100f0e0d0c0b0a09, 0x1817161514131211, 0x201f1e1d1c1b1a19,
		0xffffffff24232221, 0xaaaaaaaaaaaaaaaa,
	}

	var want gpu.Node
	for i := range want {
		want[i] = byte(i + 1)
	}

	// The 4 bytes after a node and the lanes after it are not part of it.
	assert.Equal(t, want, gpu.NodeFromLanes(lanes))

	buffer := make([]byte, 2*gpu.NodeBufferSize+7)
	copy(buffer[gpu.NodeBufferSize:], want[:])

	assert.Equal(t, []gpu.Node{{}, want}, gpu.NodesFromBuffer(buffer))
}

func TestNewXMSSLayout(t *testing.T) {
	layout, err := gpu.NewXMSSLayout(gpu.XMSSJob{First: 5, Count: 3})
	require.NoError(t, err)

	// 3072 leaves from leaf 5120 on, and the 10 levels above them.
	assert.Zero(t, layout.SubtreeHeight)
	assert.Equal(t, uint32(5120), layout.FirstSubtree)
	assert.Equal(t, uint64(3), layout.Count)
	assert.Equal(t, 10, layout.Top())
	assert.Equal(t, uint64(3072), layout.Subtrees())
	assert.Equal(t, []uint64{0, 3072, 4608, 5376, 5760, 5952, 6048, 6096, 6120, 6132, 6138},
		layout.Offsets)
	assert.Equal(t, uint64(6141), layout.Nodes())

	offset, count := layout.Level(10)
	assert.Equal(t, uint64(6138), offset)
	assert.Equal(t, uint64(3), count)

	// The largest job, at the end of the tree: 2^22 leaves in 16 launches.
	layout, err = gpu.NewXMSSLayout(gpu.XMSSJob{First: 1<<22 - gpu.MaxXMSSNodes, Count: gpu.MaxXMSSNodes})
	require.NoError(t, err)
	assert.Equal(t, uint32(1<<32-1<<22), layout.FirstSubtree)
	assert.Equal(t, uint64(1<<23-1<<12), layout.Nodes())
	assert.Len(t, layout.Parts(16, gpu.MinPartXMSSLeaves), 16)

	rejects := []struct {
		name    string
		job     gpu.XMSSJob
		wantErr string
	}{
		{"no nodes", gpu.XMSSJob{}, "invalid number of leanXMSS nodes 0: must be between 1 and 4096"},
		{"negative count", gpu.XMSSJob{Count: -1}, "invalid number of leanXMSS nodes -1"},
		{"too many nodes", gpu.XMSSJob{Count: 4097}, "invalid number of leanXMSS nodes 4097"},
		{"first node past the tree", gpu.XMSSJob{First: 1 << 22, Count: 1},
			"invalid leanXMSS nodes: 1 from node 4194304 on, level 10 has 4194304"},
		{"nodes past the tree", gpu.XMSSJob{First: 1<<22 - 1, Count: 2},
			"invalid leanXMSS nodes: 2 from node 4194303 on, level 10 has 4194304"},
	}

	for _, tt := range rejects {
		t.Run(tt.name, func(t *testing.T) {
			_, err := gpu.NewXMSSLayout(tt.job)
			require.ErrorContains(t, err, tt.wantErr)
		})
	}
}

func TestXMSSNodesFromDevice(t *testing.T) {
	lanes := []uint64{0x0807060504030201, 0x100f0e0d0c0b0a09, 0xffffffffffff1211, 0xaaaaaaaaaaaaaaaa}

	var want gpu.XMSSNode
	for i := range want {
		want[i] = byte(i + 1)
	}

	// The 6 bytes after a node and the lanes after it are not part of it.
	assert.Equal(t, want, gpu.XMSSNodeFromLanes(lanes))

	buffer := make([]byte, 2*gpu.XMSSNodeBufferSize+5)
	copy(buffer[gpu.XMSSNodeBufferSize:], want[:])

	assert.Equal(t, []gpu.XMSSNode{{}, want}, gpu.XMSSNodesFromBuffer(buffer))
}
