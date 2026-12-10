//go:build darwin && cgo

package metal

/*
#cgo CFLAGS: -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation -framework CoreGraphics
#include <stdlib.h>
#include "launcher.h"
*/
import "C"

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"sync"
	"time"
	"unsafe"

	"github.com/sirupsen/logrus"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/kernel"
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one: a
// 318 MiB tree buffer for the key over all slots.
const DefaultSubtreeHeight = 10

const (
	// nameSize is the size of the buffer a device name is read into.
	nameSize = 256
	// errorSize is the size of the buffer the launcher writes its errors into; a
	// shader compiler log has to fit.
	errorSize = 4096
)

// shaderSource is the shader of the VRF tree without the definition of SUBH, the
// subtree height, which is prepended when a device is opened.
//
//go:embed vrf.metal
var shaderSource string

// The shader of the tree of a leanXMSS key is xmss.h of the kernel package between a
// prelude, which gives it the keccak_f of the VRF shader, and the entry points.
var (
	//go:embed xmss_prelude.metal
	xmssPreludeSource string

	//go:embed xmss_entry.metal
	xmssEntrySource string
)

// librarySource is the source of the Metal library of a worker with the given subtree
// height: the VRF shader, then the leanXMSS shader.
func librarySource(subtreeHeight int) string {
	return fmt.Sprintf("#define SUBH %d\n", subtreeHeight) + shaderSource +
		xmssPreludeSource + kernel.XMSSSource() + xmssEntrySource
}

// errClosed is returned by a worker that was closed.
var errClosed = errors.New("the metal worker is closed")

type provider struct {
	log logrus.FieldLogger
}

var _ gpu.Provider = (*provider)(nil)

// NewProvider returns the provider of the Metal devices of this Mac.
func NewProvider(log logrus.FieldLogger) gpu.Provider {
	return &provider{log: log.WithField("package", "metal")}
}

// Backend implements gpu.Provider.
func (*provider) Backend() gpu.Backend {
	return gpu.BackendMetal
}

// Available implements gpu.Provider.
func (*provider) Available() error {
	return nil
}

// Devices implements gpu.Provider. The index of a device is its position in the
// list of MTLCopyAllDevices.
func (p *provider) Devices(ctx context.Context) ([]gpu.Device, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	count := int(C.pqvrf_metal_device_count())
	devices := make([]gpu.Device, 0, count)

	for index := range count {
		var (
			name   [nameSize]C.char
			memory C.uint64_t
		)

		if C.pqvrf_metal_device_info(C.int(index), &name[0], C.int(len(name)), &memory) != 0 {
			return nil, fmt.Errorf("metal device %d went away while listing the devices", index)
		}

		devices = append(devices, &device{info: gpu.Info{
			Backend: gpu.BackendMetal,
			Index:   index,
			Name:    C.GoString(&name[0]),
			Memory:  uint64(memory),
		}})
	}

	p.log.WithField("devices", len(devices)).Debug("listed the metal devices")

	return devices, nil
}

type device struct {
	info gpu.Info
}

var _ gpu.Device = (*device)(nil)

// Info implements gpu.Device.
func (d *device) Info() gpu.Info {
	return d.info
}

// Open implements gpu.Device: it compiles the shader for the subtree height of opts
// and builds both pipelines.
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

	source := C.CString(librarySource(subtreeHeight))
	defer C.free(unsafe.Pointer(source))

	var (
		handle unsafe.Pointer
		errMsg [errorSize]C.char
	)

	start := time.Now()

	if C.pqvrf_metal_new(C.int(d.info.Index), source, &handle,
		&errMsg[0], C.int(len(errMsg))) != 0 {
		return nil, fmt.Errorf("failed to open %s (%s): %s",
			d.info.ID(), d.info.Name, C.GoString(&errMsg[0]))
	}

	log.WithFields(logrus.Fields{
		"package":        "metal",
		"device":         d.info.ID(),
		"name":           d.info.Name,
		"subtree_height": subtreeHeight,
		"duration":       time.Since(start),
	}).Debug("compiled the metal shader")

	return &worker{info: d.info, subtreeHeight: subtreeHeight, handle: handle}, nil
}

type worker struct {
	info          gpu.Info
	subtreeHeight int

	mu     sync.Mutex
	handle unsafe.Pointer // the launcher's worker, nil once closed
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

// HashTree implements gpu.Worker. The context is checked before the job is handed
// to the device; a job that runs is not interrupted.
func (w *worker) HashTree(ctx context.Context, job gpu.TreeJob) (*gpu.TreeResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	layout, err := gpu.NewLayout(job, w.subtreeHeight)
	if err != nil {
		return nil, err
	}

	lanes := prefixToLanes(job.Prefix)
	words := make([]uint32, nodeLanes*job.Count)

	w.mu.Lock()
	defer w.mu.Unlock()

	if w.handle == nil {
		return nil, errClosed
	}

	// The job may have waited for another one.
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	var errMsg [errorSize]C.char

	if C.pqvrf_metal_run(w.handle, (*C.uint32_t)(unsafe.Pointer(&lanes[0])),
		C.uint32_t(layout.FirstSubtree), C.uint64_t(layout.Count), C.int(layout.Top()),
		(*C.uint32_t)(unsafe.Pointer(&words[0])), &errMsg[0], C.int(len(errMsg))) != 0 {
		return nil, fmt.Errorf("%s failed to hash the nodes: %s",
			w.info.ID(), C.GoString(&errMsg[0]))
	}

	return resultFromLanes(words, job.Count)
}

// HashXMSS implements gpu.Worker. The context is checked before the job is handed to
// the device; a job that runs is not interrupted.
func (w *worker) HashXMSS(ctx context.Context, job gpu.XMSSJob) (*gpu.XMSSResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	layout, err := gpu.NewXMSSLayout(job)
	if err != nil {
		return nil, err
	}

	key := job.Key
	lanes := make([]uint64, gpu.XMSSNodeLanes*job.Count)

	w.mu.Lock()
	defer w.mu.Unlock()

	if w.handle == nil {
		return nil, errClosed
	}

	// The job may have waited for another one.
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	var errMsg [errorSize]C.char

	if C.pqvrf_metal_xmss(w.handle, (*C.uint64_t)(unsafe.Pointer(&key[0])),
		C.uint32_t(layout.FirstSubtree), C.uint64_t(layout.Count),
		(*C.uint64_t)(unsafe.Pointer(&lanes[0])), &errMsg[0], C.int(len(errMsg))) != 0 {
		return nil, fmt.Errorf("%s failed to hash the leanXMSS nodes: %s",
			w.info.ID(), C.GoString(&errMsg[0]))
	}

	result := &gpu.XMSSResult{Nodes: make([]gpu.XMSSNode, job.Count)}

	for i := range result.Nodes {
		result.Nodes[i] = gpu.XMSSNodeFromLanes(lanes[i*gpu.XMSSNodeLanes:])
	}

	return result, nil
}

// Close implements gpu.Worker. It releases the device objects once; further calls
// do nothing.
func (w *worker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()

	if w.handle != nil {
		C.pqvrf_metal_free(w.handle)
		w.handle = nil
	}

	return nil
}
