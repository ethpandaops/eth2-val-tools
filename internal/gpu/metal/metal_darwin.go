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
)

// DefaultSubtreeHeight is the subtree height of a worker opened without one: a
// 128 MiB tree buffer at depth 31.
const DefaultSubtreeHeight = 10

const (
	// maxTopLevels is the largest number of levels above the subtrees: the shader
	// addresses the subtrees with 32 bits.
	maxTopLevels = 32
	// nameSize is the size of the buffer a device name is read into.
	nameSize = 256
	// errorSize is the size of the buffer the launcher writes its errors into; a
	// shader compiler log has to fit.
	errorSize = 4096
)

// shaderSource is the shader without the definition of SUBH, the subtree height,
// which is prepended when a device is opened.
//
//go:embed vrf.metal
var shaderSource string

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

	if err := gpu.ValidateSubtreeHeight(subtreeHeight, gpu.MaxSubtreeHeight); err != nil {
		return nil, err
	}

	source := C.CString(fmt.Sprintf("#define SUBH %d\n", subtreeHeight) + shaderSource)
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

	if err := gpu.ValidateSubtreeHeight(w.subtreeHeight, job.Depth); err != nil {
		return nil, err
	}

	top := job.Depth - w.subtreeHeight
	if top > maxTopLevels {
		return nil, fmt.Errorf("invalid tree depth %d: metal hashes at most %d levels "+
			"above subtrees of height %d", job.Depth, maxTopLevels, w.subtreeHeight)
	}

	lanes := prefixToLanes(job.Prefix)
	words := make([]uint32, nodeLanes*(top+2))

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
		C.int(job.Depth), C.int(w.subtreeHeight),
		(*C.uint32_t)(unsafe.Pointer(&words[0])), &errMsg[0], C.int(len(errMsg))) != 0 {
		return nil, fmt.Errorf("%s failed to hash the tree: %s",
			w.info.ID(), C.GoString(&errMsg[0]))
	}

	return resultFromLanes(words, top)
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
