// Package kernel owns the GPU kernel that hashes the VRF Merkle tree: one source in the C
// subset that nvcc, OpenCL C 1.2 and a host C compiler accept (platform.h, vrf.h), the thin
// entry files vrf.cu and vrf.cl, and the compiled CUDA fatbin.
//
// The CUDA backend loads the committed fatbin, the OpenCL backend compiles the sources at
// run time. The fatbin is built reproducibly from platform.h, vrf.h and vrf.cu with
// 'make kernels-docker' in the repository root; fatbin/SOURCE.sha256 records the sources
// it was built from, and the tests of this package fail when they no longer match.
//
// The package has no build constraints and binds no driver, so it builds and its tests
// run on every platform.
package kernel

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	_ "embed" // the kernel sources and the fatbin are embedded
	"encoding/hex"
	"fmt"
	"io"
	"sync"
)

// Names of the two kernel entry points, the same in the CUDA image and the OpenCL program.
const (
	// EntrySubtree hashes whole subtrees of leaves into their roots, one per thread.
	EntrySubtree = "subtree"
	// EntryReduce hashes pairs of nodes into their parents, one per thread.
	EntryReduce = "reduce"
)

var (
	//go:embed platform.h
	platformSource string

	//go:embed vrf.h
	vrfSource string

	//go:embed vrf.cu
	cudaSource string

	//go:embed vrf.cl
	openCLSource string

	//go:embed fatbin/vrf.fatbin.gz
	fatbinGzip []byte

	// builtSourceHash is the SourceHash of the sources the committed fatbin was built from.
	//
	//go:embed fatbin/SOURCE.sha256
	builtSourceHash string
)

var cudaImage = sync.OnceValues(func() ([]byte, error) {
	reader, err := gzip.NewReader(bytes.NewReader(fatbinGzip))
	if err != nil {
		return nil, fmt.Errorf("decompress the cuda kernel: %w", err)
	}

	image, err := io.ReadAll(reader)
	if err != nil {
		return nil, fmt.Errorf("decompress the cuda kernel: %w", err)
	}

	if err := reader.Close(); err != nil {
		return nil, fmt.Errorf("decompress the cuda kernel: %w", err)
	}

	return image, nil
})

// CUDAImage returns the gunzipped fatbin for cuModuleLoadData; decompressed once.
// Every call returns the same slice: callers must not modify it.
func CUDAImage() ([]byte, error) {
	return cudaImage()
}

// OpenCLSources returns the program sources in the order they must be passed to
// clCreateProgramWithSource: platform.h, vrf.h, vrf.cl.
func OpenCLSources() []string {
	return []string{platformSource, vrfSource, openCLSource}
}

// SourceHash is the sha256 (hex) of platform.h | vrf.h | vrf.cu.
func SourceHash() string {
	hash := sha256.New()
	hash.Write([]byte(platformSource))
	hash.Write([]byte(vrfSource))
	hash.Write([]byte(cudaSource))

	return hex.EncodeToString(hash.Sum(nil))
}
