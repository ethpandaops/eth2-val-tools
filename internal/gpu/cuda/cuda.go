//go:build (linux || windows) && (amd64 || arm64)

// Package cuda is the NVIDIA backend of the VRF tree hasher. It calls the CUDA driver
// API (libcuda.so.1 / nvcuda.dll, part of every NVIDIA driver) through purego and loads
// the kernel the kernel package ships compiled: neither cgo nor a CUDA toolkit is needed
// to build or to run it.
//
// Every worker owns one OS thread for its whole life. The driver binds a context to a
// thread, so all driver state of a worker (context, stream, module, buffers) lives on
// that thread and nowhere else: the package keeps no state besides the bound symbol
// table.
//
// The workers of one device share its primary context. Each queues its copies and
// launches on a stream of its own and waits for that stream only, so a worker never
// waits for the kernels of another one.
package cuda

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one.
const DefaultSubtreeHeight = 10

const (
	// vendor is the vendor every device of this backend reports.
	vendor = "NVIDIA"
	// blockSize is the thread block size of a launch. The kernels return at once for
	// threads beyond the count they are given, so grids are rounded up to it.
	//
	// A block is placed on a multiprocessor as a whole, and the subtree and the leanXMSS
	// leaves kernels take more than 128 registers a thread: of blocks of 256 threads only
	// one fits on a multiprocessor of 65536 registers, of blocks of 128 three do. On an
	// RTX 3090 that is 384 instead of 256 threads per multiprocessor, and 5% less time
	// for a VRF key and for a leanXMSS key. Blocks of 64 threads gain nothing more.
	blockSize = 128
	// subtreeParts is the number of launches the subtrees of one job are split into,
	// which bounds the time of one launch and lets a job stop between them.
	subtreeParts = 16
	// nodeSize is the size of a tree node in a device buffer, in bytes.
	nodeSize = gpu.NodeBufferSize
	// xmssNodeSize is the size of a node of a leanXMSS key in a device buffer.
	xmssNodeSize = gpu.XMSSNodeBufferSize
	// prefixSize is the size of the job prefix in bytes: 7 keccak lanes.
	prefixSize = 56
	// deviceNameSize is the size of the buffer a device name is read into.
	deviceNameSize = 256
	// mebibyte is the unit device memory is reported in.
	mebibyte = 1 << 20
	// streamNonBlocking is CU_STREAM_NON_BLOCKING: the stream does not wait for the
	// work on the default stream of the context.
	streamNonBlocking = 1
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

	if err := gpu.ValidateSubtreeHeight(subtreeHeight); err != nil {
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

// request is one job on its way to the thread of the worker.
type request struct {
	// run hashes the job on the session, on the worker thread, with the context of the
	// call that brought it.
	run   func(s *session) (any, error)
	reply chan reply // buffered: the worker never waits for a caller that gave up
}

type reply struct {
	result any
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
	result, err := w.do(ctx, func(s *session) (any, error) { return s.hashTree(ctx, job) })
	if err != nil {
		return nil, err
	}

	tree, ok := result.(*gpu.TreeResult)
	if !ok {
		return nil, errors.New("the cuda worker returned no tree result")
	}

	return tree, nil
}

// HashXMSS implements gpu.Worker. When ctx is cancelled it returns at once; the thread
// stops the job at its next launch boundary and then serves the next one.
func (w *worker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	result, err := w.do(ctx, func(s *session) (any, error) { return s.hashXMSS(ctx, job) })
	if err != nil {
		return nil, err
	}

	nodes, ok := result.(*gpu.XMSSResult)
	if !ok {
		return nil, errors.New("the cuda worker returned no leanXMSS result")
	}

	return nodes, nil
}

// do hands a job to the worker thread and waits for its result.
func (w *worker) do(ctx context.Context, run func(s *session) (any, error)) (any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	req := &request{run: run, reply: make(chan reply, 1)}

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
			result, err := req.run(s)
			req.reply <- reply{result: result, err: err}
		case <-w.quit:
			w.closeErr = s.close()

			w.log.WithError(w.closeErr).Debug("closed the cuda worker")

			return
		}
	}
}

// launchArgs holds the values the kernels are launched with. The driver takes a kernel
// parameter list as an array of pointers to the values; both live here, in the heap
// allocated session, so that they have a fixed address for the duration of a call.
type launchArgs struct {
	// subtree(pre, out, first, base, count, subh)
	prefix  uint64
	nodes   uint64
	first   uint32
	base    uint32
	count   uint32
	height  uint32
	subtree [6]unsafe.Pointer

	// reduce(in, out, count)
	in     uint64
	out    uint64
	pairs  uint32
	reduce [3]unsafe.Pointer

	// xmss_leaves(key, out, first, base, count), key in the prefix buffer
	xmssNodes  uint64
	xmssFirst  uint32
	xmssBase   uint32
	xmssCount  uint32
	xmssLeaves [5]unsafe.Pointer

	// xmss_reduce(key, in, out, level, first, count)
	xmssIn     uint64
	xmssOut    uint64
	xmssLevel  uint32
	xmssIndex  uint32
	xmssPairs  uint32
	xmssReduce [6]unsafe.Pointer
}

// bind points the parameter lists at the values, in the order of the kernel signatures.
//
//nolint:gosec // G103: the driver takes a parameter list as untyped pointers to the values
func (a *launchArgs) bind() {
	a.subtree = [6]unsafe.Pointer{
		unsafe.Pointer(&a.prefix),
		unsafe.Pointer(&a.nodes),
		unsafe.Pointer(&a.first),
		unsafe.Pointer(&a.base),
		unsafe.Pointer(&a.count),
		unsafe.Pointer(&a.height),
	}
	a.reduce = [3]unsafe.Pointer{
		unsafe.Pointer(&a.in),
		unsafe.Pointer(&a.out),
		unsafe.Pointer(&a.pairs),
	}
	a.xmssLeaves = [5]unsafe.Pointer{
		unsafe.Pointer(&a.prefix),
		unsafe.Pointer(&a.xmssNodes),
		unsafe.Pointer(&a.xmssFirst),
		unsafe.Pointer(&a.xmssBase),
		unsafe.Pointer(&a.xmssCount),
	}
	a.xmssReduce = [6]unsafe.Pointer{
		unsafe.Pointer(&a.prefix),
		unsafe.Pointer(&a.xmssIn),
		unsafe.Pointer(&a.xmssOut),
		unsafe.Pointer(&a.xmssLevel),
		unsafe.Pointer(&a.xmssIndex),
		unsafe.Pointer(&a.xmssPairs),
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

	retained  bool    // the primary context of the device is retained
	stream    uintptr // CUstream of the worker, every copy and launch is queued on it
	module    uintptr // CUmodule
	subtree   uintptr // CUfunction
	reduce    uintptr // CUfunction
	prefix    uint64  // CUdeviceptr of the 56-byte prefix of a tree, or key of a leanXMSS job
	nodes     uint64  // CUdeviceptr of the node buffer
	nodesSize uint64  // bytes, 0 when there is none

	// prefixLanes is the host memory the prefix buffer is written from.
	prefixLanes [7]uint64

	xmssLeaves    uintptr // CUfunction
	xmssReduce    uintptr // CUfunction
	xmssNodes     uint64  // CUdeviceptr of the node buffer of leanXMSS jobs
	xmssNodesSize uint64  // bytes, 0 when there is none

	args launchArgs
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

	if rc := s.drv.cuStreamCreate(&s.stream, streamNonBlocking); rc != cuSuccess {
		s.stream = 0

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

	for _, entry := range []struct {
		function *uintptr
		name     string
	}{
		{&s.xmssLeaves, kernel.EntryXMSSLeaves},
		{&s.xmssReduce, kernel.EntryXMSSReduce},
	} {
		if rc := s.drv.cuModuleGetFunction(entry.function, s.module, entry.name); rc != cuSuccess {
			return fmt.Errorf("no %s kernel: %w", entry.name, s.drv.wrap("cuModuleGetFunction", rc))
		}
	}

	if rc := s.drv.cuMemAlloc(&s.prefix, prefixSize); rc != cuSuccess {
		return s.drv.wrap("cuMemAlloc_v2", rc)
	}

	s.args.bind()

	return nil
}

// close releases everything open acquired and hashTree allocated. It runs on the
// worker thread, after open succeeded or failed.
func (s *session) close() error {
	errs := make([]error, 0, 8)

	// A job that stopped early may have left a copy of its prefix queued: nothing is
	// freed while the stream still works.
	if s.stream != 0 {
		if rc := s.drv.cuStreamSynchronize(s.stream); rc != cuSuccess {
			errs = append(errs, s.drv.wrap("cuStreamSynchronize", rc))
		}
	}

	if err := s.freeNodes(); err != nil {
		errs = append(errs, err)
	}

	if err := s.freeXMSSNodes(); err != nil {
		errs = append(errs, err)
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

		s.module, s.subtree, s.reduce, s.xmssLeaves, s.xmssReduce = 0, 0, 0, 0, 0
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

// resizeNodes makes the node buffer size bytes long. It is reallocated only when the
// size changes: keys over one range of slots, the normal case, reuse it.
func (s *session) resizeNodes(size uint64) error {
	if s.nodesSize == size {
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

// hashTree runs one job: the subtree kernel writes the root of every subtree to level 0
// of the node buffer, the reduce kernel hashes each level into the next one behind it,
// and the nodes of the last level, those of the job, are read back.
func (s *session) hashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	layout, err := gpu.NewLayout(job, s.subtreeHeight)
	if err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if err := s.resizeNodes(layout.Nodes() * nodeSize); err != nil {
		return nil, err
	}

	if err := s.writePrefix(job.Prefix); err != nil {
		return nil, err
	}

	if err := s.launchSubtrees(ctx, layout); err != nil {
		return nil, err
	}

	if err := s.launchReduce(layout); err != nil {
		return nil, err
	}

	offset, count := layout.Level(layout.Top())

	return s.readNodes(offset, count)
}

// launchSubtrees hashes all subtrees into level 0, in parts, and waits for each part.
// It returns ctx.Err() between two parts when ctx is cancelled: no kernel is running
// then.
func (s *session) launchSubtrees(ctx context.Context, layout gpu.Layout) error {
	s.args.prefix = s.prefix
	s.args.nodes = s.nodes
	s.args.first = layout.FirstSubtree
	s.args.height = uint32(layout.SubtreeHeight)

	for _, part := range layout.Parts(subtreeParts, gpu.MinPartSubtrees) {
		if err := ctx.Err(); err != nil {
			return err
		}

		s.args.base = part.Base
		s.args.count = part.Count

		if rc := s.launch(s.subtree, s.args.count, &s.args.subtree[0]); rc != cuSuccess {
			return fmt.Errorf("the subtree kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}

		if err := s.wait("the subtree kernel"); err != nil {
			return err
		}
	}

	return nil
}

// launchReduce hashes every level into the one above it and waits for all of them. The
// launches queue up on the device in order, so one wait at the end is enough.
func (s *session) launchReduce(layout gpu.Layout) error {
	for k := range layout.Top() {
		in, _ := layout.Level(k)
		out, pairs := layout.Level(k + 1)

		s.args.in = s.nodes + in*nodeSize
		s.args.out = s.nodes + out*nodeSize
		s.args.pairs = uint32(pairs)

		if rc := s.launch(s.reduce, s.args.pairs, &s.args.reduce[0]); rc != cuSuccess {
			// Let the launches before this one finish: the buffer they write to may be
			// freed by the next job. The launch failure is the error to report.
			_ = s.drv.cuStreamSynchronize(s.stream)

			return fmt.Errorf("the reduce kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
	}

	if err := s.wait("the reduce kernel"); err != nil {
		return err
	}

	return nil
}

// launch starts function on count threads with the parameter list params. The driver
// copies the parameter values before it returns.
func (s *session) launch(function uintptr, count uint32, params *unsafe.Pointer) cuResult {
	grid := (count + blockSize - 1) / blockSize

	rc := s.drv.cuLaunchKernel(function, grid, 1, 1, blockSize, 1, 1, 0, s.stream, params, nil)
	runtime.KeepAlive(s)

	return rc
}

// wait blocks until everything queued on the stream of the worker is done, and reports
// a failure of it as one of what, the kernel that was queued last.
func (s *session) wait(what string) error {
	if rc := s.drv.cuStreamSynchronize(s.stream); rc != cuSuccess {
		return fmt.Errorf("%s failed: %w", what, s.drv.wrap("cuStreamSynchronize", rc))
	}

	return nil
}

// writePrefix queues the copy of the 7 lanes of a job, the prefix of a tree or the key
// of a leanXMSS job, to the prefix buffer. The driver may read the host memory after
// the call returned, so the lanes are copied from the session, which neither moves nor
// goes away, and not from the job.
func (s *session) writePrefix(lanes [7]uint64) error {
	s.prefixLanes = lanes

	rc := s.drv.cuMemcpyHtoDAsync(s.prefix, &s.prefixLanes[0], prefixSize, s.stream)
	if rc != cuSuccess {
		return s.drv.wrap("cuMemcpyHtoDAsync_v2", rc)
	}

	return nil
}

// read copies size bytes at source of a device buffer into lanes, after everything
// queued on the stream before, and waits for the copy.
func (s *session) read(lanes []uint64, source, size uint64) error {
	if rc := s.drv.cuMemcpyDtoHAsync(&lanes[0], source, uintptr(size), s.stream); rc != cuSuccess {
		// Let what is queued finish: the buffers it uses may be freed by the next job.
		_ = s.drv.cuStreamSynchronize(s.stream)

		return s.drv.wrap("cuMemcpyDtoHAsync_v2", rc)
	}

	return s.wait("the copy of the nodes")
}

// readNodes reads count nodes from the node at offset of the node buffer on. The device
// holds a node as 5 lanes; its bytes are the lanes in little-endian order.
func (s *session) readNodes(offset, count uint64) (*gpu.TreeResult, error) {
	lanes := make([]uint64, count*gpu.NodeLanes)

	if err := s.read(lanes, s.nodes+offset*nodeSize, count*nodeSize); err != nil {
		return nil, err
	}

	result := &gpu.TreeResult{Nodes: make([]gpu.Node, count)}

	for i := range result.Nodes {
		result.Nodes[i] = gpu.NodeFromLanes(lanes[i*gpu.NodeLanes:])
	}

	return result, nil
}

// freeXMSSNodes frees the node buffer of leanXMSS jobs, if there is one.
func (s *session) freeXMSSNodes() error {
	if s.xmssNodesSize == 0 {
		return nil
	}

	rc := s.drv.cuMemFree(s.xmssNodes)
	s.xmssNodes, s.xmssNodesSize = 0, 0

	if rc != cuSuccess {
		return s.drv.wrap("cuMemFree_v2", rc)
	}

	return nil
}

// resizeXMSSNodes makes the node buffer of leanXMSS jobs size bytes long. It is
// reallocated only when the size changes: the jobs of a key, but for its last, are of
// one size.
func (s *session) resizeXMSSNodes(size uint64) error {
	if s.xmssNodesSize == size {
		return nil
	}

	if err := s.freeXMSSNodes(); err != nil {
		return err
	}

	if rc := s.drv.cuMemAlloc(&s.xmssNodes, uintptr(size)); rc != cuSuccess {
		s.xmssNodes = 0

		return fmt.Errorf("failed to allocate the leanXMSS node buffer of %d MiB on %s: %w",
			size/mebibyte, s.info.Name, s.drv.wrap("cuMemAlloc_v2", rc))
	}

	s.xmssNodesSize = size

	return nil
}

// hashXMSS runs one leanXMSS job: the leaves kernel writes every leaf below the nodes of
// the job to level 0 of the node buffer, the reduce kernel hashes each level into the
// next one behind it, and the nodes of level 10, those of the job, are read back.
func (s *session) hashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	layout, err := gpu.NewXMSSLayout(job)
	if err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if err := s.resizeXMSSNodes(layout.Nodes() * xmssNodeSize); err != nil {
		return nil, err
	}

	if err := s.writePrefix(job.Key); err != nil {
		return nil, err
	}

	s.args.prefix = s.prefix
	s.args.xmssNodes = s.xmssNodes
	s.args.xmssFirst = layout.FirstSubtree

	// The leaves in parts, each waited for: between two of them no kernel is running
	// and a cancelled job stops.
	for _, part := range layout.Parts(subtreeParts, gpu.MinPartXMSSLeaves) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		s.args.xmssBase = part.Base
		s.args.xmssCount = part.Count

		if rc := s.launch(s.xmssLeaves, part.Count, &s.args.xmssLeaves[0]); rc != cuSuccess {
			return nil, fmt.Errorf("the leanXMSS leaves kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}

		if err := s.wait("the leanXMSS leaves kernel"); err != nil {
			return nil, err
		}
	}

	// The levels queue up on the device in order, so one wait at the end is enough.
	for k := range layout.Top() {
		in, _ := layout.Level(k)
		out, pairs := layout.Level(k + 1)

		s.args.xmssIn = s.xmssNodes + in*xmssNodeSize
		s.args.xmssOut = s.xmssNodes + out*xmssNodeSize
		s.args.xmssLevel = uint32(k + 1)
		s.args.xmssIndex = layout.FirstSubtree >> (k + 1)
		s.args.xmssPairs = uint32(pairs)

		if rc := s.launch(s.xmssReduce, s.args.xmssPairs, &s.args.xmssReduce[0]); rc != cuSuccess {
			// Let the launches before this one finish: the buffer they write to may be
			// freed by the next job. The launch failure is the error to report.
			_ = s.drv.cuStreamSynchronize(s.stream)

			return nil, fmt.Errorf("the leanXMSS reduce kernel failed to launch: %w",
				s.drv.wrap("cuLaunchKernel", rc))
		}
	}

	if err := s.wait("the leanXMSS reduce kernel"); err != nil {
		return nil, err
	}

	offset, count := layout.Level(layout.Top())
	lanes := make([]uint64, count*gpu.XMSSNodeLanes)

	if err := s.read(lanes, s.xmssNodes+offset*xmssNodeSize, count*xmssNodeSize); err != nil {
		return nil, err
	}

	result := &gpu.XMSSResult{Nodes: make([]gpu.XMSSNode, count)}

	for i := range result.Nodes {
		result.Nodes[i] = gpu.XMSSNodeFromLanes(lanes[i*gpu.XMSSNodeLanes:])
	}

	return result, nil
}
