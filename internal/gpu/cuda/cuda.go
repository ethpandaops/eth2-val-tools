//go:build (linux || windows) && (amd64 || arm64)

// Package cuda is the NVIDIA backend of the VRF tree hasher. It calls the CUDA driver
// API (libcuda.so.1 / nvcuda.dll, part of every NVIDIA driver) through purego and loads
// the kernel the kernel package ships compiled: neither cgo nor a CUDA toolkit is needed
// to build or to run it.
//
// Every worker owns one OS thread for its whole life. The driver binds a context to a
// thread, so all driver state of a worker (context, stream, module, buffers) lives on that
// thread and nowhere else: the package keeps no state besides the bound symbol table.
package cuda

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one.
const DefaultSubtreeHeight = 6

const (
	// vendor is the vendor every device of this backend reports.
	vendor = "NVIDIA"
	// blockSize is the thread block size of the generic subtree and reduce kernels.
	blockSize = 256
	// smemBlockSize is the thread block size of subtree_smem, subtree_1 and subtree_16t.
	smemBlockSize = 128
	// bitSlicedSubtreesPerBlock is the number of subtrees per block of subtree_16t
	// (8 half-warps x 32 subtrees/half-warp).
	bitSlicedSubtreesPerBlock = 256
	// bitSlicedGroupSize is the number of subtrees processed together by one half-warp.
	bitSlicedGroupSize = 32
	// bitSlicedSmemPerLevel is the dynamic shared memory per subtree level for subtree_16t
	// (16 u32 words/thread x 128 threads x 4 bytes).
	bitSlicedSmemPerLevel = 16 * smemBlockSize * 4
	// megachunkBlockSize is the thread block size of subtree_8t_megachunk and reduce_8t_bitsliced.
	megachunkBlockSize = 128
	// megachunkFinalBlockSize is the thread block size of reduce_8t_bitsliced_final (one warp).
	megachunkFinalBlockSize = 32
	// megachunkGroupsPerBlock is the number of 8-thread quarter-warps per 128-thread block.
	megachunkGroupsPerBlock = megachunkBlockSize / 8
	// megachunkSmemPerLevel is the dynamic shared memory per level for 128-thread 8T kernels
	// (32 u32 words/thread x 128 threads x 4 bytes = 16 KiB).
	megachunkSmemPerLevel = 32 * megachunkBlockSize * 4
	// megachunkFinalSmemPerLevel is the dynamic shared memory per level for reduce_8t_bitsliced_final
	// (32 u32 words/thread x 32 threads x 4 bytes = 4 KiB).
	megachunkFinalSmemPerLevel = 32 * megachunkFinalBlockSize * 4
	// maxMegachunkSubtreeHeight is the highest subtree height handled by subtree_8t_megachunk;
	// heights 7..8 use subtree_16t to preserve multi-block occupancy.
	maxMegachunkSubtreeHeight = 6
	// minMegachunkTopLevels is the minimum number of levels above subtrees for 8T-MC
	// (32 mega-chunks = 2^5).
	minMegachunkTopLevels = 5
	// maxMegachunkReduceLevels is the maximum number of levels reduced per reduce_8t_bitsliced pass.
	maxMegachunkReduceLevels = 5
	// topGatherBlockSize is the thread block size of reduce_top_gather.
	topGatherBlockSize = 512
	// maxTopGatherLevels is the maximum number of top levels reduced inside shared memory.
	maxTopGatherLevels = 10
	// maxSmemSubtreeHeight is the highest subtree height handled by subtree_16t / subtree_smem.
	maxSmemSubtreeHeight = 8
	// cuDeviceAttrComputeCapabilityMajor is CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR.
	cuDeviceAttrComputeCapabilityMajor = 75
	// cuDeviceAttrMaxSharedMemoryPerBlockOptin is CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN.
	cuDeviceAttrMaxSharedMemoryPerBlockOptin = 97
	// cuFuncAttrSharedSizeBytes is CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES.
	cuFuncAttrSharedSizeBytes = 1
	// cuFuncAttrMaxDynamicSharedSizeBytes is CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
	cuFuncAttrMaxDynamicSharedSizeBytes = 8
	// cuFuncAttrPreferredSharedMemCarveout is CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT.
	cuFuncAttrPreferredSharedMemCarveout = 9
	// cuSharedMemCarveoutMaxShared requests the maximum shared memory carveout (100%).
	cuSharedMemCarveoutMaxShared = 100
	// nodeSize is the size of a tree node in bytes: 4 keccak lanes.
	nodeSize = 32
	// nodeLanes is the number of 64-bit lanes of a tree node.
	nodeLanes = 4
	// prefixSize is the size of the job prefix in bytes: 7 keccak lanes.
	prefixSize = 56
	// maxTop is the highest number of levels above the subtrees: the kernels count
	// subtrees in 32 bits.
	maxTop = 31
	// maxResultNodes is the maximum number of nodes gathered for a tree:
	// FirstSubtree + maxTop Siblings + Root.
	maxResultNodes = maxTop + 2
	// deviceNameSize is the size of the buffer a device name is read into.
	deviceNameSize = 256
	// mebibyte is the unit device memory is reported in.
	mebibyte = 1 << 20
	// cuStreamNonBlocking creates a stream that does not synchronize with stream 0.
	cuStreamNonBlocking = 1
	// padEnd is the final Keccak-256 rate padding bit in lane 16.
	padEnd uint64 = 0x8000000000000000
)

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the cuda worker is closed")

type provider struct {
	log logrus.FieldLogger
}

var _ gpu.Provider = (*provider)(nil)

// NewProvider returns the provider of the NVIDIA GPUs the CUDA driver lists.
func NewProvider(log logrus.FieldLogger) gpu.Provider {
	return &provider{log: log.WithField("package", "cuda")}
}

// Backend implements gpu.Provider.
func (*provider) Backend() gpu.Backend {
	return gpu.BackendCUDA
}

// Available implements gpu.Provider: the driver library loads and initialises, and the
// embedded kernel image decodes.
func (*provider) Available() error {
	if _, err := loadDriver(); err != nil {
		return err
	}

	if _, err := kernel.CUDAImage(); err != nil {
		return err
	}

	return nil
}

// Devices implements gpu.Provider.
func (p *provider) Devices(ctx context.Context) ([]gpu.Device, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	drv, err := loadDriver()
	if err != nil {
		return nil, err
	}

	image, err := kernel.CUDAImage()
	if err != nil {
		return nil, err
	}

	var count int32
	if rc := drv.cuDeviceGetCount(&count); rc != cuSuccess {
		return nil, drv.wrap("cuDeviceGetCount", rc)
	}

	devices := make([]gpu.Device, 0, count)

	for ordinal := range count {
		dev := &device{
			drv:   drv,
			image: image,
			info:  gpu.Info{Backend: gpu.BackendCUDA, Index: int(ordinal), Vendor: vendor},
		}

		if rc := drv.cuDeviceGet(&dev.handle, ordinal); rc != cuSuccess {
			return nil, drv.wrap("cuDeviceGet", rc)
		}

		var name [deviceNameSize]byte
		if rc := drv.cuDeviceGetName(&name[0], deviceNameSize, dev.handle); rc != cuSuccess {
			return nil, drv.wrap("cuDeviceGetName", rc)
		}

		dev.info.Name = goString(name[:])

		var memory uintptr
		if rc := drv.cuDeviceTotalMem(&memory, dev.handle); rc != cuSuccess {
			return nil, drv.wrap("cuDeviceTotalMem_v2", rc)
		}

		dev.info.Memory = uint64(memory)

		p.log.WithFields(logrus.Fields{
			"device": dev.info.ID(),
			"name":   dev.info.Name,
			"memory": dev.info.Memory,
		}).Debug("found a cuda device")

		devices = append(devices, dev)
	}

	return devices, nil
}

// goString returns the bytes of buffer before its first NUL.
func goString(buffer []byte) string {
	if end := bytes.IndexByte(buffer, 0); end >= 0 {
		buffer = buffer[:end]
	}

	return string(buffer)
}

type device struct {
	drv    *driver
	image  []byte // the kernel image, shared and read-only
	info   gpu.Info
	handle int32 // CUdevice
}

var _ gpu.Device = (*device)(nil)

// Info implements gpu.Device.
func (d *device) Info() gpu.Info {
	return d.info
}

// Open implements gpu.Device. It starts the thread of the worker, which retains the
// primary context of the device, loads the kernel and allocates the prefix buffer.
// Several workers may be open on one device at a time.
func (d *device) Open(
	ctx context.Context, log logrus.FieldLogger, opts gpu.Options,
) (gpu.Worker, error) {
	subtreeHeight := opts.SubtreeHeight
	if subtreeHeight == 0 {
		subtreeHeight = DefaultSubtreeHeight
	}

	if err := gpu.ValidateSubtreeHeight(subtreeHeight, gpu.MaxSubtreeHeight); err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w := &worker{
		log: log.WithFields(logrus.Fields{
			"package": "cuda",
			"device":  d.info.ID(),
		}),
		info:          d.info,
		subtreeHeight: subtreeHeight,
		requests:      make(chan *request),
		quit:          make(chan struct{}),
		done:          make(chan struct{}),
	}

	opened := make(chan error, 1)

	go w.run(&session{
		drv:           d.drv,
		image:         d.image,
		info:          d.info,
		handle:        d.handle,
		subtreeHeight: subtreeHeight,
	}, opened)

	// Opening is not interruptible: the driver calls take as long as they take.
	if err := <-opened; err != nil {
		<-w.done

		return nil, fmt.Errorf("failed to open %s: %w", d.info.ID(), err)
	}

	if err := ctx.Err(); err != nil {
		return nil, errors.Join(err, w.Close())
	}

	w.log.WithFields(logrus.Fields{
		"name":           d.info.Name,
		"subtree_height": subtreeHeight,
	}).Debug("opened the cuda worker")

	return w, nil
}

// request is one HashTree call on its way to the thread of the worker.
type request struct {
	ctx   context.Context // of the call: it travels with the job to the worker thread
	job   gpu.TreeJob
	reply chan reply // buffered: the worker never waits for a caller that gave up
}

type reply struct {
	result *gpu.TreeResult
	err    error
}

// worker is the handle of one worker thread. It holds no driver state: that lives in
// the session, which only the thread touches.
type worker struct {
	log           logrus.FieldLogger
	info          gpu.Info
	subtreeHeight int

	requests chan *request
	quit     chan struct{} // closed by Close
	done     chan struct{} // closed by the thread when it is gone

	closeOnce sync.Once
	closeErr  error // set by the thread before it closes done
}

var _ gpu.Worker = (*worker)(nil)

// Info implements gpu.Worker.
func (w *worker) Info() gpu.Info {
	return w.info
}

// SubtreeHeight implements gpu.Worker.
func (w *worker) SubtreeHeight() int {
	return w.subtreeHeight
}

// HashTree implements gpu.Worker. When ctx is cancelled it returns at once; the thread
// stops the job at its next launch boundary and then serves the next one.
func (w *worker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	req := &request{ctx: ctx, job: job, reply: make(chan reply, 1)}

	select {
	case w.requests <- req:
	case <-w.done:
		return nil, errClosed
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	select {
	case answer := <-req.reply:
		return answer.result, answer.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Close implements gpu.Worker. It stops the thread, which finishes the job it is
// working on, frees the buffers, unloads the kernel and releases the context. Further
// calls return the result of the first.
func (w *worker) Close() error {
	w.closeOnce.Do(func() {
		close(w.quit)
	})

	<-w.done

	return w.closeErr
}

// run is the worker thread. It never unlocks the OS thread: the thread ends with the
// goroutine, and with it whatever the driver keeps per thread.
func (w *worker) run(s *session, opened chan<- error) {
	defer close(w.done)

	runtime.LockOSThread()

	if err := s.open(); err != nil {
		opened <- errors.Join(err, s.close())

		return
	}

	opened <- nil

	for {
		select {
		case req := <-w.requests:
			result, err := s.hashTree(req.ctx, req.job)
			req.reply <- reply{result: result, err: err}
		case <-w.quit:
			w.closeErr = s.close()

			w.log.WithError(w.closeErr).Debug("closed the cuda worker")

			return
		}
	}
}

// secretPre matches struct SecretPre in vrf.cu byte-for-byte.
type secretPre struct {
	p0, p1, p3, p4, p5, p6 uint64
	d0, p0XorRolP2         uint64
	b0, b2, b3, b5, b7, b9 uint64
	b11, b12, b14, b18     uint64
	b19, b20, b21, b23     uint64
}

func makeSecretPre(pre [7]uint64) secretPre {
	p0, p1, p2, p3, p4, p5, p6 := pre[0], pre[1], pre[2], pre[3], pre[4], pre[5], pre[6]
	c1 := p1 ^ p6 ^ padEnd
	c2, c3, c4 := p2, p3, p4
	d0 := c4 ^ bits.RotateLeft64(c1, 1)
	d2 := c1 ^ bits.RotateLeft64(c3, 1)
	d3 := c2 ^ bits.RotateLeft64(c4, 1)

	return secretPre{
		p0: p0, p1: p1, p3: p3, p4: p4, p5: p5, p6: p6,
		d0: d0, p0XorRolP2: p0 ^ bits.RotateLeft64(c2, 1),
		b0:  p0 ^ d0,
		b2:  bits.RotateLeft64(d2, 43),
		b3:  bits.RotateLeft64(d3, 21),
		b5:  bits.RotateLeft64(p3^d3, 28),
		b7:  bits.RotateLeft64(d0, 3),
		b9:  bits.RotateLeft64(d2, 61),
		b11: bits.RotateLeft64(d2, 6),
		b12: bits.RotateLeft64(d3, 25),
		b14: bits.RotateLeft64(d0, 18),
		b18: bits.RotateLeft64(d2, 15),
		b19: bits.RotateLeft64(d3, 56),
		b20: bits.RotateLeft64(p2^d2, 62),
		b21: bits.RotateLeft64(d3, 55),
		b23: bits.RotateLeft64(d0, 41),
	}
}

// launchArgs holds the values the kernels are launched with. The driver takes a kernel
// parameter list as an array of pointers to the values; both live here, in the heap
// allocated session, so that they have a fixed address for the duration of a call.
type launchArgs struct {
	// subtree(pre, out, base, count, subh)
	prefix  uint64
	nodes   uint64
	base    uint32
	count   uint32
	height  uint32
	subtree [5]unsafe.Pointer

	// subtree_smem(sp, out, base, count, subh) / subtree_1(sp, out, base, count) /
	// subtree_16t(sp, out, base, count, subh) /
	// subtree_8t_megachunk(sp, out_bs, base_m, count_m, subh, mc_shift)
	sp          secretPre
	mcShift     uint32
	subtreeSmem [5]unsafe.Pointer
	subtree1    [4]unsafe.Pointer
	subtree8t   [6]unsafe.Pointer

	// reduce_8t_bitsliced(in_bs, out_bs, result_buf, out_m, level_base, r_lvl) /
	// reduce_8t_bitsliced_final(in_bs, result_buf, level_base, r_lvl)
	bsIn          uint64
	bsOut         uint64
	bsResult      uint64
	bsOutM        uint32
	bsLevelBase   uint32
	bsRLvl        uint32
	reduce8t      [6]unsafe.Pointer
	reduce8tFinal [4]unsafe.Pointer

	// reduce(in, out, count)
	in     uint64
	out    uint64
	pairs  uint32
	reduce [3]unsafe.Pointer

	// reduce_top_gather(nodes, out, subtrees, first_level, top, top_levels)
	gatherNodes      uint64
	gatherOut        uint64
	gatherSubtrees   uint64
	gatherFirstLevel uint32
	gatherTop        uint32
	gatherTopLevels  uint32
	gather           [6]unsafe.Pointer
}

// bind points the parameter lists at the values, in the order of the kernel signatures.
//
//nolint:gosec // G103: the driver takes a parameter list as untyped pointers to the values
func (a *launchArgs) bind() {
	a.subtree = [5]unsafe.Pointer{
		unsafe.Pointer(&a.prefix),
		unsafe.Pointer(&a.nodes),
		unsafe.Pointer(&a.base),
		unsafe.Pointer(&a.count),
		unsafe.Pointer(&a.height),
	}
	a.subtreeSmem = [5]unsafe.Pointer{
		unsafe.Pointer(&a.sp),
		unsafe.Pointer(&a.nodes),
		unsafe.Pointer(&a.base),
		unsafe.Pointer(&a.count),
		unsafe.Pointer(&a.height),
	}
	a.subtree1 = [4]unsafe.Pointer{
		unsafe.Pointer(&a.sp),
		unsafe.Pointer(&a.nodes),
		unsafe.Pointer(&a.base),
		unsafe.Pointer(&a.count),
	}
	a.subtree8t = [6]unsafe.Pointer{
		unsafe.Pointer(&a.sp),
		unsafe.Pointer(&a.nodes),
		unsafe.Pointer(&a.base),
		unsafe.Pointer(&a.count),
		unsafe.Pointer(&a.height),
		unsafe.Pointer(&a.mcShift),
	}
	a.reduce8t = [6]unsafe.Pointer{
		unsafe.Pointer(&a.bsIn),
		unsafe.Pointer(&a.bsOut),
		unsafe.Pointer(&a.bsResult),
		unsafe.Pointer(&a.bsOutM),
		unsafe.Pointer(&a.bsLevelBase),
		unsafe.Pointer(&a.bsRLvl),
	}
	a.reduce8tFinal = [4]unsafe.Pointer{
		unsafe.Pointer(&a.bsIn),
		unsafe.Pointer(&a.bsResult),
		unsafe.Pointer(&a.bsLevelBase),
		unsafe.Pointer(&a.bsRLvl),
	}
	a.reduce = [3]unsafe.Pointer{
		unsafe.Pointer(&a.in),
		unsafe.Pointer(&a.out),
		unsafe.Pointer(&a.pairs),
	}
	a.gather = [6]unsafe.Pointer{
		unsafe.Pointer(&a.gatherNodes),
		unsafe.Pointer(&a.gatherOut),
		unsafe.Pointer(&a.gatherSubtrees),
		unsafe.Pointer(&a.gatherFirstLevel),
		unsafe.Pointer(&a.gatherTop),
		unsafe.Pointer(&a.gatherTopLevels),
	}
}

// session is the driver state of one worker. All of it is created, used and released
// on the worker thread.
type session struct {
	drv           *driver
	image         []byte
	info          gpu.Info
	handle        int32
	subtreeHeight int

	retained          bool    // the primary context of the device is retained
	stream            uintptr // CUstream (non-blocking)
	module            uintptr // CUmodule
	subtree           uintptr // CUfunction
	subtreeSmem       uintptr // CUfunction
	subtree1          uintptr // CUfunction
	subtree16t        uintptr // CUfunction
	subtree8tMC       uintptr // CUfunction
	reduce8tBS        uintptr // CUfunction
	reduce8tBSFinal   uintptr // CUfunction
	reduce8tMaxLevels int     // max levels/pass (1..5) for reduce_8t_bitsliced
	reduce            uintptr // CUfunction
	reduceTopGather   uintptr // CUfunction
	prefix            uint64  // CUdeviceptr of the 56-byte prefix (generic fallback)
	resultBuf         uint64  // CUdeviceptr of contiguous gathered result nodes
	nodes             uint64  // CUdeviceptr of the node buffer
	nodesSize         uint64  // bytes, 0 when there is none

	args        launchArgs
	resultLanes [maxResultNodes * nodeLanes]uint64
}

// open binds the primary context of the device to the thread and loads the kernel.
// After a failure close releases what was acquired.
func (s *session) open() error {
	if len(s.image) == 0 {
		return errors.New("the cuda kernel image is empty")
	}

	var cuContext uintptr
	if rc := s.drv.cuDevicePrimaryCtxRetain(&cuContext, s.handle); rc != cuSuccess {
		return s.drv.wrap("cuDevicePrimaryCtxRetain", rc)
	}

	s.retained = true

	if rc := s.drv.cuCtxSetCurrent(cuContext); rc != cuSuccess {
		return s.drv.wrap("cuCtxSetCurrent", rc)
	}

	if rc := s.drv.cuStreamCreate(&s.stream, cuStreamNonBlocking); rc != cuSuccess {
		return s.drv.wrap("cuStreamCreate", rc)
	}

	// The image is a fatbin: it carries its own length and needs no terminator.
	if rc := s.drv.cuModuleLoadData(&s.module, &s.image[0]); rc != cuSuccess {
		return fmt.Errorf("the nvidia driver does not load the kernel, it may be too old: %w",
			s.drv.wrap("cuModuleLoadData", rc))
	}

	if rc := s.drv.cuModuleGetFunction(&s.subtree, s.module, kernel.EntrySubtree); rc != cuSuccess {
		return fmt.Errorf("no %s kernel: %w", kernel.EntrySubtree,
			s.drv.wrap("cuModuleGetFunction", rc))
	}

	if rc := s.drv.cuModuleGetFunction(&s.reduce, s.module, kernel.EntryReduce); rc != cuSuccess {
		return fmt.Errorf("no %s kernel: %w", kernel.EntryReduce,
			s.drv.wrap("cuModuleGetFunction", rc))
	}

	if rc := s.drv.cuModuleGetFunction(&s.reduceTopGather, s.module, "reduce_top_gather"); rc != cuSuccess {
		return fmt.Errorf("no reduce_top_gather kernel: %w",
			s.drv.wrap("cuModuleGetFunction", rc))
	}

	// Optional optimized subtree entry points; fall back cleanly to subtree if absent.
	_ = s.drv.cuModuleGetFunction(&s.subtreeSmem, s.module, "subtree_smem")
	_ = s.drv.cuModuleGetFunction(&s.subtree1, s.module, "subtree_1")
	_ = s.drv.cuModuleGetFunction(&s.subtree16t, s.module, "subtree_16t")
	_ = s.drv.cuModuleGetFunction(&s.subtree8tMC, s.module, "subtree_8t_megachunk")
	_ = s.drv.cuModuleGetFunction(&s.reduce8tBS, s.module, "reduce_8t_bitsliced")
	_ = s.drv.cuModuleGetFunction(&s.reduce8tBSFinal, s.module, "reduce_8t_bitsliced_final")

	s.configureBitSliced()

	if rc := s.drv.cuMemAlloc(&s.prefix, prefixSize); rc != cuSuccess {
		return s.drv.wrap("cuMemAlloc_v2", rc)
	}

	if rc := s.drv.cuMemAlloc(&s.resultBuf, maxResultNodes*nodeSize); rc != cuSuccess {
		return s.drv.wrap("cuMemAlloc_v2", rc)
	}

	s.args.bind()

	return nil
}

// configureBitSliced opts subtree_16t and the 8T mega-chunk pipeline (subtree_8t_megachunk,
// reduce_8t_bitsliced, reduce_8t_bitsliced_final) into the dynamic shared memory required by
// s.subtreeHeight on Volta+ (sm_70+) devices. Any tier whose shared-memory requirement
// exceeds CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN is cleared so hashTree falls
// back cleanly to the next tier (8T-MC -> 16T-r2 -> subtree_smem / subtree_1 -> subtree).
func (s *session) configureBitSliced() {
	clearMegachunk := func() {
		s.subtree8tMC, s.reduce8tBS, s.reduce8tBSFinal, s.reduce8tMaxLevels = 0, 0, 0, 0
	}

	var ccMajor, optinSmem int32
	if s.drv.cuDeviceGetAttribute(&ccMajor, cuDeviceAttrComputeCapabilityMajor, s.handle) != cuSuccess ||
		ccMajor < 7 ||
		s.drv.cuDeviceGetAttribute(&optinSmem, cuDeviceAttrMaxSharedMemoryPerBlockOptin, s.handle) != cuSuccess {
		s.subtree16t = 0
		clearMegachunk()

		return
	}

	// Configure 16T half-warp fallback / subh 7..8 tier.
	if s.subtree16t == 0 || s.subtreeHeight < 1 || s.subtreeHeight > maxSmemSubtreeHeight {
		s.subtree16t = 0
	} else {
		var staticSmem int32
		dynSmem := int32(s.subtreeHeight * bitSlicedSmemPerLevel)
		if s.drv.cuFuncGetAttribute(&staticSmem, cuFuncAttrSharedSizeBytes, s.subtree16t) != cuSuccess ||
			dynSmem+staticSmem > optinSmem ||
			s.drv.cuFuncSetAttribute(s.subtree16t, cuFuncAttrMaxDynamicSharedSizeBytes, dynSmem) != cuSuccess {
			s.subtree16t = 0
		} else {
			_ = s.drv.cuFuncSetAttribute(s.subtree16t, cuFuncAttrPreferredSharedMemCarveout, cuSharedMemCarveoutMaxShared)
		}
	}

	// Configure 8T quarter-warp zero-transpose mega-chunk tier (subh in 1..6).
	if s.subtree8tMC == 0 || s.reduce8tBS == 0 || s.reduce8tBSFinal == 0 ||
		s.subtreeHeight < 1 || s.subtreeHeight > maxMegachunkSubtreeHeight {
		clearMegachunk()

		return
	}

	var mcStatic, redStatic, finalStatic int32
	mcDyn := int32(s.subtreeHeight * megachunkSmemPerLevel)
	if s.drv.cuFuncGetAttribute(&mcStatic, cuFuncAttrSharedSizeBytes, s.subtree8tMC) != cuSuccess ||
		mcDyn+mcStatic > optinSmem ||
		s.drv.cuFuncSetAttribute(s.subtree8tMC, cuFuncAttrMaxDynamicSharedSizeBytes, mcDyn) != cuSuccess {
		clearMegachunk()

		return
	}

	if s.drv.cuFuncGetAttribute(&redStatic, cuFuncAttrSharedSizeBytes, s.reduce8tBS) != cuSuccess {
		clearMegachunk()

		return
	}

	maxRedLvl := 0
	for lvl := maxMegachunkReduceLevels; lvl >= 1; lvl-- {
		if int32(lvl*megachunkSmemPerLevel)+redStatic <= optinSmem {
			maxRedLvl = lvl

			break
		}
	}

	if maxRedLvl < 1 ||
		s.drv.cuFuncSetAttribute(s.reduce8tBS, cuFuncAttrMaxDynamicSharedSizeBytes, int32(maxRedLvl*megachunkSmemPerLevel)) != cuSuccess {
		clearMegachunk()

		return
	}

	finalDyn := int32(maxMegachunkReduceLevels * megachunkFinalSmemPerLevel)
	if s.drv.cuFuncGetAttribute(&finalStatic, cuFuncAttrSharedSizeBytes, s.reduce8tBSFinal) != cuSuccess ||
		finalDyn+finalStatic > optinSmem ||
		s.drv.cuFuncSetAttribute(s.reduce8tBSFinal, cuFuncAttrMaxDynamicSharedSizeBytes, finalDyn) != cuSuccess {
		clearMegachunk()

		return
	}

	s.reduce8tMaxLevels = maxRedLvl

	// Best-effort carveout hints to maximize concurrent blocks/SM on Volta+/Ampere/Hopper/Blackwell.
	_ = s.drv.cuFuncSetAttribute(s.subtree8tMC, cuFuncAttrPreferredSharedMemCarveout, cuSharedMemCarveoutMaxShared)
	_ = s.drv.cuFuncSetAttribute(s.reduce8tBS, cuFuncAttrPreferredSharedMemCarveout, cuSharedMemCarveoutMaxShared)
	_ = s.drv.cuFuncSetAttribute(s.reduce8tBSFinal, cuFuncAttrPreferredSharedMemCarveout, cuSharedMemCarveoutMaxShared)
}

// close releases everything open acquired and hashTree allocated. It runs on the
// worker thread, after open succeeded or failed.
func (s *session) close() error {
	errs := make([]error, 0, 7)

	if err := s.freeNodes(); err != nil {
		errs = append(errs, err)
	}

	if s.resultBuf != 0 {
		if rc := s.drv.cuMemFree(s.resultBuf); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuMemFree_v2", rc))
		}

		s.resultBuf = 0
	}

	if s.prefix != 0 {
		if rc := s.drv.cuMemFree(s.prefix); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuMemFree_v2", rc))
		}

		s.prefix = 0
	}

	if s.module != 0 {
		if rc := s.drv.cuModuleUnload(s.module); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuModuleUnload", rc))
		}

		s.module, s.subtree, s.reduce = 0, 0, 0
		s.subtreeSmem, s.subtree1, s.subtree16t, s.reduceTopGather = 0, 0, 0, 0
		s.subtree8tMC, s.reduce8tBS, s.reduce8tBSFinal, s.reduce8tMaxLevels = 0, 0, 0, 0
	}

	if s.stream != 0 {
		if rc := s.drv.cuStreamDestroy(s.stream); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuStreamDestroy_v2", rc))
		}

		s.stream = 0
	}

	if s.retained {
		if rc := s.drv.cuCtxSetCurrent(0); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuCtxSetCurrent", rc))
		}

		if rc := s.drv.cuDevicePrimaryCtxRelease(s.handle); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuDevicePrimaryCtxRelease_v2", rc))
		}

		s.retained = false
	}

	return errors.Join(errs...)
}

// freeNodes frees the node buffer, if there is one.
func (s *session) freeNodes() error {
	if s.nodesSize == 0 {
		return nil
	}

	rc := s.drv.cuMemFree(s.nodes)
	s.nodes, s.nodesSize = 0, 0

	if rc != cuSuccess {
		return s.drv.wrap("cuMemFree_v2", rc)
	}

	return nil
}

// resizeNodes makes sure the node buffer holds at least size bytes. It grows in place
// (freeing first, so peak memory stays at one buffer) and never shrinks.
func (s *session) resizeNodes(size uint64) error {
	if size <= s.nodesSize {
		return nil
	}

	if err := s.freeNodes(); err != nil {
		return err
	}

	if s.info.Memory != 0 && size > s.info.Memory {
		return fmt.Errorf(
			"the tree buffer needs %d MiB of gpu memory, %s has %d MiB: raise the subtree height (--gpu-subtree-height)",
			size/mebibyte, s.info.Name, s.info.Memory/mebibyte)
	}

	if rc := s.drv.cuMemAlloc(&s.nodes, uintptr(size)); rc != cuSuccess {
		s.nodes = 0

		return fmt.Errorf(
			"failed to allocate the tree buffer of %d MiB on %s: %w: raise the subtree height (--gpu-subtree-height)",
			size/mebibyte, s.info.Name, s.drv.wrap("cuMemAlloc_v2", rc))
	}

	s.nodesSize = size

	return nil
}

// hashTree runs one job asynchronously on s.stream with a single sync at completion.
func (s *session) hashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	if err := gpu.ValidateSubtreeHeight(s.subtreeHeight, job.Depth); err != nil {
		return nil, err
	}

	externalTop := job.Depth - s.subtreeHeight
	if externalTop > maxTop {
		return nil, fmt.Errorf("invalid tree depth %d: a subtree height of %d allows up to %d",
			job.Depth, s.subtreeHeight, s.subtreeHeight+maxTop)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	internalSubh := s.subtreeHeight
	firstLevel := 0
	internalTop := job.Depth - internalSubh
	subtrees := uint64(1) << internalTop

	if err := s.resizeNodes(2 * subtrees * nodeSize); err != nil {
		return nil, err
	}

	s.args.sp = makeSecretPre(job.Prefix)
	s.args.nodes = s.nodes
	s.args.height = uint32(internalSubh)

	if s.subtree8tMC != 0 && internalTop >= minMegachunkTopLevels {
		if err := s.runMegachunk(ctx, job.Depth, subtrees, internalSubh, internalTop); err != nil {
			return nil, err
		}
	} else {
		if err := s.launchSubtrees(ctx, job.Prefix, subtrees, internalSubh); err != nil {
			return nil, err
		}

		topLevels := min(internalTop, maxTopGatherLevels)
		reduceLevels := internalTop - topLevels

		if err := s.launchReduceLevels(subtrees, reduceLevels); err != nil {
			return nil, err
		}

		// Reduce the top <= 10 levels in one shared-memory block and pack
		// [FirstSubtree, Siblings[0..externalTop-1], Root] into s.resultBuf.
		s.args.gatherNodes = s.nodes
		s.args.gatherOut = s.resultBuf
		s.args.gatherSubtrees = subtrees
		s.args.gatherFirstLevel = uint32(firstLevel)
		s.args.gatherTop = uint32(internalTop)
		s.args.gatherTopLevels = uint32(topLevels)

		if rc := s.drv.cuLaunchKernel(
			s.reduceTopGather, 1, 1, 1, topGatherBlockSize, 1, 1, 0, s.stream, &s.args.gather[0], nil,
		); rc != cuSuccess {
			_ = s.drv.cuStreamSynchronize(s.stream)
			return nil, fmt.Errorf("the reduce_top_gather kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
		runtime.KeepAlive(s)
	}

	numOut := externalTop + 2
	if rc := s.drv.cuMemcpyDtoHAsync(
		&s.resultLanes[0], s.resultBuf, uintptr(numOut*nodeSize), s.stream,
	); rc != cuSuccess {
		_ = s.drv.cuStreamSynchronize(s.stream)
		return nil, s.drv.wrap("cuMemcpyDtoHAsync_v2", rc)
	}

	if rc := s.drv.cuStreamSynchronize(s.stream); rc != cuSuccess {
		return nil, fmt.Errorf("the cuda stream failed: %w", s.drv.wrap("cuStreamSynchronize", rc))
	}

	result := &gpu.TreeResult{Siblings: make([][32]byte, externalTop)}
	result.FirstSubtree = unpackNode(s.resultLanes[0:nodeLanes])
	for k := range externalTop {
		off := (1 + k) * nodeLanes
		result.Siblings[k] = unpackNode(s.resultLanes[off : off+nodeLanes])
	}
	rootOff := (1 + externalTop) * nodeLanes
	result.Root = unpackNode(s.resultLanes[rootOff : rootOff+nodeLanes])

	return result, nil
}

// runMegachunk queues the zero-transpose 8T mega-chunk subtree kernel, multi-level
// bit-sliced reducers, and fused final warp reduction onto s.stream. Output lands in
// s.resultBuf as [FirstSubtree, Siblings[0..top-1], Root].
func (s *session) runMegachunk(
	ctx context.Context, depth int, subtrees uint64, subh, top int,
) error {
	const subtreeParts = 8
	nM := subtrees >> minMegachunkTopLevels
	parts := uint64(subtreeParts)
	if nM < subtreeParts {
		parts = 1
	}

	countM := uint32(nM / parts)
	s.args.count = countM
	s.args.mcShift = uint32(depth - minMegachunkTopLevels)

	grid := (countM + megachunkGroupsPerBlock - 1) / megachunkGroupsPerBlock
	smem := uint32(subh) * megachunkSmemPerLevel

	for part := range parts {
		if err := ctx.Err(); err != nil {
			_ = s.drv.cuStreamSynchronize(s.stream)

			return err
		}

		s.args.base = uint32(part) * countM

		if rc := s.drv.cuLaunchKernel(
			s.subtree8tMC, grid, 1, 1, megachunkBlockSize, 1, 1, smem,
			s.stream, &s.args.subtree8t[0], nil,
		); rc != cuSuccess {
			_ = s.drv.cuStreamSynchronize(s.stream)

			return fmt.Errorf("the subtree_8t_megachunk kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
		runtime.KeepAlive(s)
	}

	// Ping-pong bit-sliced buffers across the two halves of s.nodes (each subtrees * nodeSize bytes).
	src := s.nodes
	dst := s.nodes + subtrees*nodeSize
	curM := nM
	levelBase := 0
	remaining := top - minMegachunkTopLevels
	s.args.bsResult = s.resultBuf

	for remaining > maxMegachunkReduceLevels {
		step := min(remaining, s.reduce8tMaxLevels)
		nextM := curM >> step

		s.args.bsIn = src
		s.args.bsOut = dst
		s.args.bsOutM = uint32(nextM)
		s.args.bsLevelBase = uint32(levelBase)
		s.args.bsRLvl = uint32(step)

		rGrid := (s.args.bsOutM + megachunkGroupsPerBlock - 1) / megachunkGroupsPerBlock
		rSmem := uint32(step) * megachunkSmemPerLevel

		if rc := s.drv.cuLaunchKernel(
			s.reduce8tBS, rGrid, 1, 1, megachunkBlockSize, 1, 1, rSmem,
			s.stream, &s.args.reduce8t[0], nil,
		); rc != cuSuccess {
			_ = s.drv.cuStreamSynchronize(s.stream)

			return fmt.Errorf("the reduce_8t_bitsliced kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
		runtime.KeepAlive(s)

		src, dst = dst, src
		curM = nextM
		levelBase += step
		remaining -= step
	}

	s.args.bsIn = src
	s.args.bsLevelBase = uint32(levelBase)
	s.args.bsRLvl = uint32(remaining)

	fSmem := uint32(remaining) * megachunkFinalSmemPerLevel
	if rc := s.drv.cuLaunchKernel(
		s.reduce8tBSFinal, 1, 1, 1, megachunkFinalBlockSize, 1, 1, fSmem,
		s.stream, &s.args.reduce8tFinal[0], nil,
	); rc != cuSuccess {
		_ = s.drv.cuStreamSynchronize(s.stream)

		return fmt.Errorf("the reduce_8t_bitsliced_final kernel failed to launch: %w",
			s.drv.wrap("cuLaunchKernel", rc))
	}
	runtime.KeepAlive(s)

	return nil
}

// launchSubtrees queues the subtree/leaf kernel(s) asynchronously onto s.stream.
func (s *session) launchSubtrees(
	ctx context.Context, prefix [7]uint64, subtrees uint64, subh int,
) error {
	const subtreeParts = 8
	parts := uint64(subtreeParts)
	if subtrees < subtreeParts {
		parts = 1
	}
	s.args.count = uint32(subtrees / parts)

	var fn uintptr
	var bs uint32
	var grid uint32
	var smem uint32
	var params *unsafe.Pointer

	switch {
	case subh >= 1 && subh <= maxSmemSubtreeHeight && s.subtree16t != 0 &&
		s.args.count >= bitSlicedGroupSize && s.args.count%bitSlicedGroupSize == 0:
		fn = s.subtree16t
		bs = smemBlockSize
		grid = (s.args.count + bitSlicedSubtreesPerBlock - 1) / bitSlicedSubtreesPerBlock
		smem = uint32(subh) * bitSlicedSmemPerLevel
		params = &s.args.subtreeSmem[0]
	case subh == 1 && s.subtree1 != 0:
		fn = s.subtree1
		bs = smemBlockSize
		grid = (s.args.count + bs - 1) / bs
		params = &s.args.subtree1[0]
	case subh >= 2 && subh <= maxSmemSubtreeHeight && s.subtreeSmem != 0:
		fn = s.subtreeSmem
		bs = smemBlockSize
		grid = (s.args.count + bs - 1) / bs
		smem = uint32(subh) * nodeSize * smemBlockSize
		params = &s.args.subtreeSmem[0]
	default:
		if rc := s.drv.cuMemcpyHtoDAsync(s.prefix, &prefix[0], prefixSize, s.stream); rc != cuSuccess {
			return s.drv.wrap("cuMemcpyHtoDAsync_v2", rc)
		}
		s.args.prefix = s.prefix
		fn = s.subtree
		bs = blockSize
		grid = (s.args.count + bs - 1) / bs
		params = &s.args.subtree[0]
	}

	for part := range parts {
		if err := ctx.Err(); err != nil {
			_ = s.drv.cuStreamSynchronize(s.stream)
			return err
		}

		s.args.base = uint32(part) * s.args.count

		if rc := s.drv.cuLaunchKernel(fn, grid, 1, 1, bs, 1, 1, smem, s.stream, params, nil); rc != cuSuccess {
			_ = s.drv.cuStreamSynchronize(s.stream)
			return fmt.Errorf("the subtree kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
		runtime.KeepAlive(s)
	}

	return nil
}

// launchReduceLevels queues levels 0 .. levels-1 asynchronously onto s.stream.
func (s *session) launchReduceLevels(subtrees uint64, levels int) error {
	var inOff uint64
	levelLen := subtrees

	for range levels {
		outOff := inOff + levelLen
		pairs := levelLen >> 1

		s.args.in = s.nodes + inOff*nodeSize
		s.args.out = s.nodes + outOff*nodeSize
		s.args.pairs = uint32(pairs)

		grid := (s.args.pairs + blockSize - 1) / blockSize
		if rc := s.drv.cuLaunchKernel(
			s.reduce, grid, 1, 1, blockSize, 1, 1, 0, s.stream, &s.args.reduce[0], nil,
		); rc != cuSuccess {
			_ = s.drv.cuStreamSynchronize(s.stream)
			return fmt.Errorf("the reduce kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
		runtime.KeepAlive(s)

		inOff = outOff
		levelLen = pairs
	}

	return nil
}

func unpackNode(lanes []uint64) [32]byte {
	var node [32]byte
	for i, lane := range lanes {
		binary.LittleEndian.PutUint64(node[8*i:], lane)
	}

	return node
}
