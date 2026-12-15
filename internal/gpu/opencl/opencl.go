//go:build (linux || windows || darwin) && (amd64 || arm64)

// Package opencl is the OpenCL backend of the VRF tree hasher. The ICD loader
// (libOpenCL.so.1, OpenCL.dll or the macOS framework) is bound at run time with purego,
// so the binary needs neither the OpenCL headers nor cgo. The driver compiles the kernel
// source of package kernel when a device is opened; the compiled program is kept in the
// user cache directory and loaded from there the next time.
package opencl

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"runtime"
	"strings"
	"sync"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one: a 318 MiB
// tree buffer for the key over all slots.
const DefaultSubtreeHeight = 10

// Environment variables of the backend.
const (
	// EnvDarwin enables the backend on macOS, where it is off because Apple's OpenCL is
	// deprecated and Metal is the backend.
	EnvDarwin = "ETH2_VAL_TOOLS_OPENCL_DARWIN"
	// EnvCPU makes the backend list CPU devices too (tests with pocl).
	EnvCPU = "ETH2_VAL_TOOLS_OPENCL_CPU"
)

const (
	// buildOptions are the options the program is built with.
	buildOptions = "-cl-std=CL1.2"
	// maxLocalSize is the work-group size of a launch, where the device allows it.
	maxLocalSize = 64
	// subtreeParts is the number of launches the subtrees of a job are hashed in, so
	// that a cancelled job stops soon and no launch runs for long.
	subtreeParts = 16
	// nodeSize is the size of a tree node in a device buffer, in bytes.
	nodeSize = gpu.NodeBufferSize
	// xmssNodeSize is the size of a node of a leanXMSS key in a device buffer.
	xmssNodeSize = gpu.XMSSNodeBufferSize
	// prefixSize is the size of the absorbed VRF_SECRET block prefix: 7 lanes.
	prefixSize = 7 * 8

	mebibyte = 1 << 20
)

// Debug log lines of the program cache.
const (
	logCacheHit      = "loaded the opencl program from the cache"
	logCacheRejected = "dropped the cached opencl program, building from source"
	logCacheStored   = "stored the opencl program in the cache"
	logBuilt         = "built the opencl program from source"
)

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the opencl worker is closed")

var (
	_ gpu.Provider = (*provider)(nil)
	_ gpu.Device   = (*device)(nil)
	_ gpu.Worker   = (*worker)(nil)
)

type provider struct {
	log logrus.FieldLogger
	// cacheDir is the directory of the program cache; "" selects cacheDir().
	cacheDir string
}

// NewProvider returns the provider of the OpenCL devices. It lists the GPUs of every
// installed OpenCL platform, and the CPU devices too when EnvCPU is set.
func NewProvider(log logrus.FieldLogger) gpu.Provider {
	return newProvider(log, "")
}

// newProvider is NewProvider with the directory of the program cache.
func newProvider(log logrus.FieldLogger, cacheDir string) *provider {
	return &provider{
		log:      log.WithField("package", "opencl"),
		cacheDir: cacheDir,
	}
}

// envEnabled reports whether the value of an environment variable switches a feature on.
func envEnabled(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "0", "false", "no", "off":
		return false
	default:
		return true
	}
}

// darwinEnabled reports whether the backend may be used on goos: everywhere but on
// macOS, and there only when EnvDarwin is set.
func darwinEnabled(goos string, env func(string) string) bool {
	return goos != "darwin" || envEnabled(env(EnvDarwin))
}

// deviceTypes returns the CL_DEVICE_TYPE mask of the devices to list.
func deviceTypes(env func(string) string) uint64 {
	if envEnabled(env(EnvCPU)) {
		return clDeviceTypeGPU | clDeviceTypeCPU
	}

	return clDeviceTypeGPU
}

// Backend implements gpu.Provider.
func (p *provider) Backend() gpu.Backend {
	return gpu.BackendOpenCL
}

// Available implements gpu.Provider.
func (p *provider) Available() error {
	_, _, err := p.platforms()

	return err
}

// platforms returns the library and the platforms of the installed drivers, or why the
// backend cannot be used.
func (p *provider) platforms() (*clLib, []uintptr, error) {
	if !darwinEnabled(runtime.GOOS, os.Getenv) {
		return nil, nil, fmt.Errorf(
			"opencl is disabled on macOS, metal is used there (%s=1 enables it)", EnvDarwin)
	}

	lib, err := loadCL()
	if err != nil {
		return nil, nil, err
	}

	platforms, err := lib.platformIDs()
	if err != nil {
		return nil, nil, fmt.Errorf("failed to list the opencl platforms: %w", err)
	}

	if len(platforms) == 0 {
		return nil, nil, errors.New("no opencl platform found: no driver with opencl is installed")
	}

	return lib, platforms, nil
}

// Devices implements gpu.Provider. The devices are listed in the order of the platforms
// and, within a platform, in the order the platform reports them. A platform or device
// that cannot be queried is left out.
func (p *provider) Devices(ctx context.Context) ([]gpu.Device, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	lib, platforms, err := p.platforms()
	if err != nil {
		return nil, err
	}

	cache := p.cache()
	types := deviceTypes(os.Getenv)
	devices := make([]gpu.Device, 0, len(platforms))

	for number, platform := range platforms {
		name, err := lib.platformString(platform, clPlatformName)
		if err != nil {
			p.log.WithError(err).WithField("platform", number).
				Debug("skipping an opencl platform: it has no name")

			continue
		}

		ids, err := lib.deviceIDs(platform, types)
		if err != nil {
			p.log.WithError(err).WithField("platform", name).
				Debug("skipping an opencl platform: its devices cannot be listed")

			continue
		}

		for _, id := range ids {
			listed, err := p.describe(lib, name, id)
			if err != nil {
				p.log.WithError(err).WithField("platform", name).
					Debug("skipping an opencl device: it cannot be queried")

				continue
			}

			listed.info.Index = len(devices)
			listed.cache = cache
			devices = append(devices, listed)
		}
	}

	return devices, nil
}

// cache returns the program cache, nil when there is no directory for it.
func (p *provider) cache() *programCache {
	dir := p.cacheDir
	if dir == "" {
		var err error

		dir, err = cacheDir()
		if err != nil {
			p.log.WithError(err).Debug("opencl programs are not cached")

			return nil
		}
	}

	return &programCache{dir: dir}
}

// describe queries what the backend needs to know of the device id.
func (p *provider) describe(lib *clLib, platform string, id uintptr) (*device, error) {
	name, err := lib.deviceString(id, clDeviceName)
	if err != nil {
		return nil, err
	}

	vendor, err := lib.deviceString(id, clDeviceVendor)
	if err != nil {
		return nil, err
	}

	listed := &device{
		log:      p.log,
		lib:      lib,
		id:       id,
		platform: platform,
		info: gpu.Info{
			Backend: gpu.BackendOpenCL,
			Name:    name,
			Vendor:  vendor,
		},
		localSize: maxLocalSize,
	}

	// The remaining parameters are not needed to list the device: without them the
	// memory is reported as unknown and the defaults apply.
	listed.info.Memory, _ = lib.deviceUint64(id, clDeviceGlobalMemSize)
	listed.maxAlloc, _ = lib.deviceUint64(id, clDeviceMaxMemAllocSize)
	listed.driverVersion, _ = lib.deviceString(id, clDriverVersion)
	listed.deviceVersion, _ = lib.deviceString(id, clDeviceVersion)

	if group, err := lib.deviceSize(id, clDeviceMaxWorkGroupSize); err == nil && group > 0 {
		listed.localSize = min(group, maxLocalSize)
	}

	return listed, nil
}

type device struct {
	log logrus.FieldLogger
	lib *clLib
	id  uintptr

	info          gpu.Info
	platform      string
	driverVersion string
	deviceVersion string
	maxAlloc      uint64  // CL_DEVICE_MAX_MEM_ALLOC_SIZE, 0 if unknown
	localSize     uintptr // work-group size of a launch
	cache         *programCache
}

// Info implements gpu.Device.
func (d *device) Info() gpu.Info {
	return d.info
}

// Open implements gpu.Device: it creates a context and a queue on the device, loads the
// program from the cache or builds it from source, and returns the worker.
func (d *device) Open(
	ctx context.Context, log logrus.FieldLogger, opts gpu.Options,
) (gpu.Worker, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	subtreeHeight := opts.SubtreeHeight
	if subtreeHeight == 0 {
		subtreeHeight = DefaultSubtreeHeight
	}

	if err := gpu.ValidateSubtreeHeight(subtreeHeight); err != nil {
		return nil, err
	}

	workerLog := d.log
	if log != nil {
		workerLog = log.WithField("package", "opencl")
	}

	w := &worker{
		log:           workerLog.WithField("device", d.info.ID()),
		lib:           d.lib,
		info:          d.info,
		subtreeHeight: subtreeHeight,
		maxAlloc:      d.maxAlloc,
		minPart:       gpu.MinPartSubtrees,
		localSize:     d.localSize,
	}

	if err := w.open(d); err != nil {
		return nil, errors.Join(
			fmt.Errorf("failed to open %s (%s): %w", d.info.ID(), d.info.Name, err), w.release())
	}

	w.log.WithFields(logrus.Fields{
		"name":           d.info.Name,
		"platform":       d.platform,
		"driver":         d.driverVersion,
		"subtree_height": subtreeHeight,
	}).Debug("opened the opencl device")

	return w, nil
}

// worker hashes trees on one opened device. Every call that touches the OpenCL objects
// holds mu.
type worker struct {
	log           logrus.FieldLogger
	lib           *clLib
	info          gpu.Info
	subtreeHeight int
	maxAlloc      uint64
	localSize     uintptr
	// minPart is the smallest number of subtrees one launch of a split job hashes.
	minPart uint64

	mu        sync.Mutex
	closed    bool
	context   uintptr
	queue     uintptr
	program   uintptr
	subtree   uintptr // kernel
	reduce    uintptr // kernel
	prefix    uintptr // buffer of prefixSize bytes: the prefix of a tree or the key of a leanXMSS job
	nodes     uintptr // buffer of nodesSize bytes, 0 before the first job
	nodesSize uint64

	xmssLeaves    uintptr // kernel
	xmssReduce    uintptr // kernel
	xmssNodes     uintptr // buffer of xmssNodesSize bytes, 0 before the first leanXMSS job
	xmssNodesSize uint64
}

// open creates the OpenCL objects of the worker. What it created before a failure is
// released by the caller.
func (w *worker) open(d *device) error {
	var code int32

	id := d.id

	w.context = w.lib.createContext(nil, 1, &id, 0, 0, &code)
	if err := clError("clCreateContext", code); err != nil {
		return err
	}

	w.queue = w.lib.createCommandQueue(w.context, id, 0, &code)
	if err := clError("clCreateCommandQueue", code); err != nil {
		return err
	}

	if err := w.loadProgram(d); err != nil {
		return err
	}

	w.prefix = w.lib.createBuffer(w.context, clMemReadOnly, prefixSize, nil, &code)

	return clError("clCreateBuffer", code)
}

// loadProgram sets the program and its two kernels: from the cached binary of the
// device if there is one the driver accepts, from source otherwise.
func (w *worker) loadProgram(d *device) error {
	sources := kernel.OpenCLSources()
	key := cacheKey(d.platform, d.info.Name, d.info.Vendor, d.driverVersion, d.deviceVersion,
		buildOptions, sources)

	if d.cache != nil && w.loadCachedProgram(d, key) {
		return nil
	}

	program, err := w.buildFromSource(d.id, sources)
	if err != nil {
		return err
	}

	w.program = program

	if err := w.createKernels(); err != nil {
		return err
	}

	w.log.Debug(logBuilt)

	if d.cache != nil {
		w.storeProgram(d.cache, key)
	}

	return nil
}

// loadCachedProgram tries the cached binary of key. An entry that is damaged or that
// the driver does not accept is deleted; the caller then builds from source.
func (w *worker) loadCachedProgram(d *device, key string) bool {
	log := w.log.WithField("cache", d.cache.path(key))

	binary, err := d.cache.load(key)
	if errors.Is(err, fs.ErrNotExist) {
		return false
	}

	if err == nil {
		err = w.useBinary(d.id, binary)
	}

	if err == nil {
		log.Debug(logCacheHit)

		return true
	}

	log.WithError(err).Debug(logCacheRejected)

	if err := d.cache.remove(key); err != nil {
		log.WithError(err).Debug("failed to drop the cached opencl program")
	}

	return false
}

// useBinary builds the program from a binary and creates its kernels. On failure the
// worker has no program.
func (w *worker) useBinary(id uintptr, binary []byte) error {
	var (
		code   int32
		status int32
	)

	length := uintptr(len(binary))
	pointer := &binary[0]

	program := w.lib.createProgramWithBinary(w.context, 1, &id, &length, &pointer, &status, &code)

	runtime.KeepAlive(binary)

	if err := clError("clCreateProgramWithBinary", code); err != nil {
		return err
	}

	w.program = program
	options := cString(buildOptions)

	err := clError("clBuildProgram", w.lib.buildProgram(program, 1, &id, &options[0], 0, 0))
	if err == nil {
		err = w.createKernels()
	}

	if err != nil {
		return errors.Join(err, w.releaseProgram())
	}

	return nil
}

// buildFromSource compiles the kernel sources for the device.
func (w *worker) buildFromSource(id uintptr, sources []string) (uintptr, error) {
	texts := make([][]byte, len(sources))
	pointers := make([]*byte, len(sources))
	lengths := make([]uintptr, len(sources))

	for i, source := range sources {
		if source == "" {
			return 0, fmt.Errorf("kernel source %d is empty", i)
		}

		texts[i] = []byte(source)
		pointers[i] = &texts[i][0]
		lengths[i] = uintptr(len(source))
	}

	var code int32

	program := w.lib.createProgramWithSource(w.context, uint32(len(sources)), &pointers[0],
		&lengths[0], &code)

	runtime.KeepAlive(texts)

	if err := clError("clCreateProgramWithSource", code); err != nil {
		return 0, err
	}

	options := cString(buildOptions)

	err := clError("clBuildProgram", w.lib.buildProgram(program, 1, &id, &options[0], 0, 0))
	buildLog := w.lib.buildLog(program, id)

	if err != nil {
		_ = w.lib.releaseProgram(program)

		return 0, fmt.Errorf("failed to build the kernel: %w, build log:\n%s", err, buildLog)
	}

	// NVIDIA's compiler prints warnings for every build, so a log is not an error.
	if buildLog != "" {
		w.log.WithField("log", buildLog).Debug("opencl build log")
	}

	return program, nil
}

// createKernels creates the two kernels of the program of the worker.
func (w *worker) createKernels() error {
	for _, entry := range []struct {
		name   string
		kernel *uintptr
	}{
		{kernel.EntrySubtree, &w.subtree},
		{kernel.EntryReduce, &w.reduce},
		{kernel.EntryXMSSLeaves, &w.xmssLeaves},
		{kernel.EntryXMSSReduce, &w.xmssReduce},
	} {
		var code int32

		name := cString(entry.name)
		*entry.kernel = w.lib.createKernel(w.program, &name[0], &code)

		if err := clError("clCreateKernel("+entry.name+")", code); err != nil {
			*entry.kernel = 0

			return err
		}
	}

	return nil
}

// storeProgram writes the binary of the built program to the cache. A failure is
// logged: the cache only saves build time.
func (w *worker) storeProgram(cache *programCache, key string) {
	log := w.log.WithField("cache", cache.path(key))

	binary, err := w.lib.programBinary(w.program)
	if err == nil {
		err = cache.store(key, binary)
	}

	if err != nil {
		log.WithError(err).Debug("failed to cache the opencl program")

		return
	}

	log.Debug(logCacheStored)
}

// Info implements gpu.Worker.
func (w *worker) Info() gpu.Info {
	return w.info
}

// SubtreeHeight implements gpu.Worker.
func (w *worker) SubtreeHeight() int {
	return w.subtreeHeight
}

// HashTree implements gpu.Worker. The node buffer holds every level from the subtrees up
// to the nodes of the job: the subtree roots first, then each next level behind the one
// before.
func (w *worker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	layout, err := gpu.NewLayout(job, w.subtreeHeight)
	if err != nil {
		return nil, err
	}

	if err := w.ensureNodes(layout.Nodes() * nodeSize); err != nil {
		return nil, err
	}

	if err := w.writePrefix(job.Prefix); err != nil {
		return nil, err
	}

	if err := w.hashSubtrees(ctx, layout); err != nil {
		return nil, err
	}

	if err := w.reduceLevels(layout); err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	offset, count := layout.Level(layout.Top())
	buffer := make([]byte, count*nodeSize)

	// The lanes of a node are little-endian on the device, so its bytes are the bytes
	// of the hash.
	if err := w.lib.readBuffer(w.queue, w.nodes, uintptr(offset*nodeSize), buffer); err != nil {
		return nil, err
	}

	return &gpu.TreeResult{Nodes: gpu.NodesFromBuffer(buffer)}, nil
}

// HashXMSS implements gpu.Worker. The node buffer holds every level from the leaves up
// to the nodes of the job: the leaves first, then each next level behind the one before.
func (w *worker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil, errClosed
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	layout, err := gpu.NewXMSSLayout(job)
	if err != nil {
		return nil, err
	}

	if err := w.ensureXMSSNodes(layout.Nodes() * xmssNodeSize); err != nil {
		return nil, err
	}

	// The key is uploaded as the kernel reads it, like the prefix of a tree.
	if err := w.writePrefix(job.Key); err != nil {
		return nil, err
	}

	if err := errors.Join(
		w.lib.setArgMem(w.xmssLeaves, 0, w.prefix),
		w.lib.setArgMem(w.xmssLeaves, 1, w.xmssNodes),
		w.lib.setArgUint32(w.xmssLeaves, 2, layout.FirstSubtree),
	); err != nil {
		return nil, err
	}

	// The leaves in parts, each waited for, so that a cancelled job stops soon.
	for _, part := range layout.Parts(subtreeParts, gpu.MinPartXMSSLeaves) {
		if err := errors.Join(
			w.lib.setArgUint32(w.xmssLeaves, 3, part.Base),
			w.lib.setArgUint32(w.xmssLeaves, 4, part.Count),
		); err != nil {
			return nil, err
		}

		if err := w.launch(w.xmssLeaves, uint64(part.Count)); err != nil {
			return nil, err
		}

		if err := clError("clFinish", w.lib.finish(w.queue)); err != nil {
			return nil, err
		}

		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	if err := errors.Join(
		w.lib.setArgMem(w.xmssReduce, 0, w.prefix),
		w.lib.setArgMem(w.xmssReduce, 1, w.xmssNodes),
	); err != nil {
		return nil, err
	}

	for k := range layout.Top() {
		in, _ := layout.Level(k)
		out, width := layout.Level(k + 1)

		if err := errors.Join(
			w.lib.setArgUint32(w.xmssReduce, 2, uint32(in)),
			w.lib.setArgUint32(w.xmssReduce, 3, uint32(out)),
			w.lib.setArgUint32(w.xmssReduce, 4, uint32(k+1)),
			w.lib.setArgUint32(w.xmssReduce, 5, layout.FirstSubtree>>(k+1)),
			w.lib.setArgUint32(w.xmssReduce, 6, uint32(width)),
		); err != nil {
			return nil, err
		}

		if err := w.launch(w.xmssReduce, width); err != nil {
			return nil, err
		}

		// Start the level on the device while the next one is set up.
		if err := clError("clFlush", w.lib.flush(w.queue)); err != nil {
			return nil, err
		}
	}

	if err := clError("clFinish", w.lib.finish(w.queue)); err != nil {
		return nil, err
	}

	offset, count := layout.Level(layout.Top())
	buffer := make([]byte, count*xmssNodeSize)

	if err := w.lib.readBuffer(w.queue, w.xmssNodes, uintptr(offset*xmssNodeSize), buffer); err != nil {
		return nil, err
	}

	return &gpu.XMSSResult{Nodes: gpu.XMSSNodesFromBuffer(buffer)}, nil
}

// ensureXMSSNodes makes the node buffer of leanXMSS jobs size bytes large. The buffer of
// the job before is kept when it has that size.
func (w *worker) ensureXMSSNodes(size uint64) error {
	if w.xmssNodes != 0 && w.xmssNodesSize == size {
		return nil
	}

	if w.maxAlloc != 0 && size > w.maxAlloc {
		return fmt.Errorf("the leanXMSS node buffer needs %d MiB, %s allows %d MiB per allocation",
			(size+mebibyte-1)/mebibyte, w.info.Name, w.maxAlloc/mebibyte)
	}

	if w.xmssNodes != 0 {
		nodes := w.xmssNodes
		w.xmssNodes, w.xmssNodesSize = 0, 0

		if err := clError("clReleaseMemObject", w.lib.releaseMemObject(nodes)); err != nil {
			return err
		}
	}

	var code int32

	nodes := w.lib.createBuffer(w.context, clMemReadWrite, uintptr(size), nil, &code)
	if err := clError("clCreateBuffer", code); err != nil {
		return fmt.Errorf("failed to allocate the leanXMSS node buffer of %d MiB: %w",
			(size+mebibyte-1)/mebibyte, err)
	}

	w.xmssNodes, w.xmssNodesSize = nodes, size

	return nil
}

// ensureNodes makes the node buffer size bytes large. The buffer of the job before is
// kept when it has that size.
func (w *worker) ensureNodes(size uint64) error {
	if w.nodes != 0 && w.nodesSize == size {
		return nil
	}

	if w.maxAlloc != 0 && size > w.maxAlloc {
		return fmt.Errorf(
			"the tree buffer needs %d MiB, %s allows %d MiB per allocation: "+
				"raise the subtree height (--gpu-subtree-height)",
			(size+mebibyte-1)/mebibyte, w.info.Name, w.maxAlloc/mebibyte)
	}

	if w.nodes != 0 {
		nodes := w.nodes
		w.nodes, w.nodesSize = 0, 0

		if err := clError("clReleaseMemObject", w.lib.releaseMemObject(nodes)); err != nil {
			return err
		}
	}

	var code int32

	nodes := w.lib.createBuffer(w.context, clMemReadWrite, uintptr(size), nil, &code)
	if err := clError("clCreateBuffer", code); err != nil {
		return fmt.Errorf("failed to allocate the tree buffer of %d MiB: %w",
			(size+mebibyte-1)/mebibyte, err)
	}

	w.nodes, w.nodesSize = nodes, size

	return nil
}

// writePrefix uploads the 7 prefix lanes as the kernel reads them: little-endian.
func (w *worker) writePrefix(prefix [7]uint64) error {
	block := make([]byte, prefixSize)
	for i, lane := range prefix {
		binary.LittleEndian.PutUint64(block[8*i:], lane)
	}

	return w.lib.writeBuffer(w.queue, w.prefix, block)
}

// hashSubtrees runs the subtree kernel over all subtrees, in subtreeParts launches. It
// waits for each launch and stops between two of them when ctx is cancelled.
func (w *worker) hashSubtrees(ctx context.Context, layout gpu.Layout) error {
	if err := errors.Join(
		w.lib.setArgMem(w.subtree, 0, w.prefix),
		w.lib.setArgMem(w.subtree, 1, w.nodes),
		w.lib.setArgUint32(w.subtree, 2, layout.FirstSubtree),
		w.lib.setArgUint32(w.subtree, 5, uint32(layout.SubtreeHeight)),
	); err != nil {
		return err
	}

	for _, part := range layout.Parts(subtreeParts, w.minPart) {
		if err := errors.Join(
			w.lib.setArgUint32(w.subtree, 3, part.Base),
			w.lib.setArgUint32(w.subtree, 4, part.Count),
		); err != nil {
			return err
		}

		if err := w.launch(w.subtree, uint64(part.Count)); err != nil {
			return err
		}

		if err := clError("clFinish", w.lib.finish(w.queue)); err != nil {
			return err
		}

		if err := ctx.Err(); err != nil {
			return err
		}
	}

	return nil
}

// reduceLevels runs the reduce kernel once per level above the subtree roots and waits
// for all of them.
func (w *worker) reduceLevels(layout gpu.Layout) error {
	if err := w.lib.setArgMem(w.reduce, 0, w.nodes); err != nil {
		return err
	}

	for k := range layout.Top() {
		in, _ := layout.Level(k)
		out, width := layout.Level(k + 1)

		if err := errors.Join(
			w.lib.setArgUint32(w.reduce, 1, uint32(in)),
			w.lib.setArgUint32(w.reduce, 2, uint32(out)),
			w.lib.setArgUint32(w.reduce, 3, uint32(width)),
		); err != nil {
			return err
		}

		if err := w.launch(w.reduce, width); err != nil {
			return err
		}

		// Start the level on the device while the next one is set up.
		if err := clError("clFlush", w.lib.flush(w.queue)); err != nil {
			return err
		}
	}

	return clError("clFinish", w.lib.finish(w.queue))
}

// launch enqueues kernel for count work-items. The global size is rounded up to the
// work-group size; the kernels return at once for the items beyond count.
func (w *worker) launch(kernel uintptr, count uint64) error {
	local := w.localSize
	global := (uintptr(count) + local - 1) / local * local

	return clError("clEnqueueNDRangeKernel", w.lib.enqueueNDRangeKernel(w.queue, kernel, 1,
		nil, &global, &local, 0, nil, nil))
}

// Close implements gpu.Worker. A second call does nothing.
func (w *worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.closed {
		return nil
	}

	w.closed = true

	return w.release()
}

// releaseProgram releases the kernels and the program.
func (w *worker) releaseProgram() error {
	failures := make([]error, 0, 5)

	for _, kernel := range []*uintptr{&w.subtree, &w.reduce, &w.xmssLeaves, &w.xmssReduce} {
		if *kernel != 0 {
			failures = append(failures,
				clError("clReleaseKernel", w.lib.releaseKernel(*kernel)))
			*kernel = 0
		}
	}

	if w.program != 0 {
		failures = append(failures, clError("clReleaseProgram", w.lib.releaseProgram(w.program)))
		w.program = 0
	}

	return errors.Join(failures...)
}

// release releases every OpenCL object of the worker, each once.
func (w *worker) release() error {
	failures := make([]error, 0, 7)

	if w.queue != 0 {
		// Nothing may still run on the objects that are released below.
		failures = append(failures, clError("clFinish", w.lib.finish(w.queue)))
	}

	for _, mem := range []*uintptr{&w.nodes, &w.xmssNodes, &w.prefix} {
		if *mem != 0 {
			failures = append(failures,
				clError("clReleaseMemObject", w.lib.releaseMemObject(*mem)))
			*mem = 0
		}
	}

	w.nodesSize, w.xmssNodesSize = 0, 0

	failures = append(failures, w.releaseProgram())

	if w.queue != 0 {
		failures = append(failures,
			clError("clReleaseCommandQueue", w.lib.releaseCommandQueue(w.queue)))
		w.queue = 0
	}

	if w.context != 0 {
		failures = append(failures, clError("clReleaseContext", w.lib.releaseContext(w.context)))
		w.context = 0
	}

	return errors.Join(failures...)
}
