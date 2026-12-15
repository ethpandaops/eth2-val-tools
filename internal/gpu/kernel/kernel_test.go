package kernel

import (
	"bytes"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// includeDirective matches an #include line, not a mention of the word in a comment.
var includeDirective = regexp.MustCompile(`(?m)^[ \t]*#[ \t]*include`)

func TestSourceHash(t *testing.T) {
	hash := SourceHash()

	require.Len(t, hash, 64)
	require.Equal(t, strings.TrimSpace(builtSourceHash), hash,
		"kernel sources changed: run 'make kernels-docker' and commit fatbin/")
	assert.Equal(t, hash, SourceHash(), "the hash is stable")
}

func TestCUDAImage(t *testing.T) {
	image, err := CUDAImage()
	require.NoError(t, err)

	// Magic 0xBA55ED50 of a fat binary, little-endian.
	require.Greater(t, len(image), 4)
	require.Equal(t, []byte{0x50, 0xed, 0x55, 0xba}, image[:4])

	for _, entry := range []string{EntrySubtree, EntryReduce, EntryXMSSLeaves, EntryXMSSReduce} {
		assert.Truef(t, bytes.Contains(image, []byte(entry)), "entry point %q is in the image", entry)
	}

	again, err := CUDAImage()
	require.NoError(t, err)
	require.Equal(t, len(image), len(again))
	assert.Same(t, &image[0], &again[0], "the image is decompressed once")
}

func TestOpenCLSources(t *testing.T) {
	sources := OpenCLSources()
	require.Len(t, sources, 4)

	tests := []struct {
		name     string
		source   string
		contains []string
	}{
		{
			name:     "platform.h",
			source:   sources[0],
			contains: []string{"__OPENCL_VERSION__", "#define PQVRF_MAX_SUBTREE_HEIGHT 16"},
		},
		{
			name:     "vrf.h",
			source:   sources[1],
			contains: []string{"void keccak_f(", "void keccak_f5(", "void leaf(", "void pair(", "void subtree_root("},
		},
		{
			name:     "xmss.h",
			source:   sources[2],
			contains: []string{"void xmss_prefix(", "void xmss_leaf(", "void xmss_node("},
		},
		{
			name:   "vrf.cl",
			source: sources[3],
			contains: []string{
				"__kernel void " + EntrySubtree + "(", "__kernel void " + EntryReduce + "(",
				"__kernel void " + EntryXMSSLeaves + "(", "__kernel void " + EntryXMSSReduce + "(",
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.NotEmpty(t, test.source)

			for _, want := range test.contains {
				assert.Contains(t, test.source, want)
			}

			// The host passes the sources as consecutive strings: an include cannot resolve.
			assert.NotRegexp(t, includeDirective, test.source)
		})
	}
}
