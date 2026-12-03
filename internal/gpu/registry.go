package gpu

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
)

// Selector terms with a fixed meaning; every other term names a backend or a device.
const (
	selectorOff  = "off"
	selectorAuto = "auto"
	selectorAll  = "all"
)

// errNoDevice is the reason logged for an available backend that lists no device.
var errNoDevice = errors.New("no device found")

// Registry enumerates the devices of the backends compiled into the binary and
// resolves --gpu selectors.
type Registry interface {
	// List returns every device of every available backend, in provider order, and
	// the reason for each unavailable backend.
	List(ctx context.Context) ([]Device, map[Backend]error)
	// Resolve turns a --gpu value into devices. The value is a comma-separated list
	// of terms; whitespace around a term is ignored, duplicates are removed and the
	// order is kept:
	//
	//	off            no devices (must be the only term)
	//	auto           all devices of the first backend that has any (must be the only term)
	//	all            all devices of all available backends
	//	<backend>      all devices of that backend ("metal", "cuda", "opencl")
	//	<backend>:<n>  one device of that backend
	//
	// "off", "auto" and "all" may resolve to no device without an error; a backend
	// or a device named explicitly must exist.
	Resolve(ctx context.Context, selector string) ([]Device, error)
}

type registry struct {
	log       logrus.FieldLogger
	providers []Provider
}

var _ Registry = (*registry)(nil)

// NewRegistry creates a registry over the given providers. Their order is the order
// of listings and the preference order of the "auto" selector.
func NewRegistry(log logrus.FieldLogger, providers ...Provider) Registry {
	return &registry{
		log:       log.WithField("package", "gpu"),
		providers: providers,
	}
}

// List implements Registry.
func (r *registry) List(ctx context.Context) ([]Device, map[Backend]error) {
	devices := make([]Device, 0, len(r.providers))
	unavailable := make(map[Backend]error, len(r.providers))

	for _, provider := range r.providers {
		listed, err := providerDevices(ctx, provider)
		if err != nil {
			unavailable[provider.Backend()] = err

			continue
		}

		devices = append(devices, listed...)
	}

	return devices, unavailable
}

// Resolve implements Registry.
func (r *registry) Resolve(ctx context.Context, selector string) ([]Device, error) {
	terms := strings.Split(selector, ",")
	for i := range terms {
		terms[i] = strings.TrimSpace(terms[i])
	}

	res := &resolution{
		registry: r,
		cache:    make(map[Backend]listing, len(r.providers)),
		seen:     make(map[string]struct{}, len(terms)),
		devices:  make([]Device, 0, len(terms)),
	}

	for _, term := range terms {
		if exclusive := strings.ToLower(term); len(terms) != 1 &&
			(exclusive == selectorOff || exclusive == selectorAuto) {
			return nil, fmt.Errorf("gpu %q cannot be combined with other gpus", term)
		}

		if err := res.resolve(ctx, term); err != nil {
			return nil, err
		}
	}

	return res.devices, nil
}

// providerDevices lists the devices of an available provider. The error says why the
// backend cannot be used.
func providerDevices(ctx context.Context, provider Provider) ([]Device, error) {
	if err := provider.Available(); err != nil {
		return nil, err
	}

	devices, err := provider.Devices(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list the devices: %w", err)
	}

	return devices, nil
}

// listing is the outcome of enumerating one provider.
type listing struct {
	devices []Device
	err     error
}

// resolution is the state of one Resolve call: every provider is enumerated at most
// once, and the selected devices are collected in order without duplicates.
type resolution struct {
	registry *registry
	cache    map[Backend]listing
	seen     map[string]struct{}
	devices  []Device
}

func (s *resolution) list(ctx context.Context, provider Provider) ([]Device, error) {
	backend := provider.Backend()

	cached, ok := s.cache[backend]
	if !ok {
		cached.devices, cached.err = providerDevices(ctx, provider)
		s.cache[backend] = cached
	}

	return cached.devices, cached.err
}

func (s *resolution) add(devices ...Device) {
	for _, device := range devices {
		id := device.Info().ID()
		if _, ok := s.seen[id]; ok {
			continue
		}

		s.seen[id] = struct{}{}
		s.devices = append(s.devices, device)
	}
}

func (s *resolution) resolve(ctx context.Context, term string) error {
	name, index, isDevice := strings.Cut(strings.ToLower(term), ":")

	switch {
	case isDevice:
		return s.resolveDevice(ctx, term, name, index)
	case name == selectorOff:
		return nil
	case name == selectorAuto:
		s.resolveAuto(ctx)

		return nil
	case name == selectorAll:
		s.resolveAll(ctx)

		return nil
	default:
		devices, err := s.backendDevices(ctx, term, name)
		if err != nil {
			return err
		}

		s.add(devices...)

		return nil
	}
}

// resolveAuto selects all devices of the first provider that has any.
func (s *resolution) resolveAuto(ctx context.Context) {
	for _, provider := range s.registry.providers {
		devices, err := s.list(ctx, provider)
		if err == nil && len(devices) == 0 {
			err = errNoDevice
		}

		if err != nil {
			s.registry.log.Infof("no %s gpu: %v", provider.Backend(), err)

			continue
		}

		s.add(devices...)

		return
	}
}

// resolveAll selects all devices of all available providers. The OpenCL devices of
// NVIDIA are left out when the CUDA provider lists a device, so that one GPU is not
// opened twice.
func (s *resolution) resolveAll(ctx context.Context) {
	listings := make([][]Device, len(s.registry.providers))
	hasCUDA := false

	for i, provider := range s.registry.providers {
		devices, err := s.list(ctx, provider)
		if err != nil {
			s.registry.log.Infof("no %s gpu: %v", provider.Backend(), err)

			continue
		}

		listings[i] = devices

		if provider.Backend() == BackendCUDA && len(devices) > 0 {
			hasCUDA = true
		}
	}

	for i, provider := range s.registry.providers {
		for _, device := range listings[i] {
			if hasCUDA && provider.Backend() == BackendOpenCL && isNVIDIA(device.Info()) {
				s.registry.log.WithField("device", device.Info().ID()).
					Debug("left out: the gpu is used through cuda")

				continue
			}

			s.add(device)
		}
	}
}

// resolveDevice selects the device "<backend>:<n>".
func (s *resolution) resolveDevice(ctx context.Context, term, backend, index string) error {
	number, err := strconv.Atoi(index)
	if err != nil || number < 0 {
		return fmt.Errorf("invalid gpu %q: want <backend>:<number>", term)
	}

	devices, err := s.backendDevices(ctx, term, backend)
	if err != nil {
		return err
	}

	for _, device := range devices {
		if device.Info().Index == number {
			s.add(device)

			return nil
		}
	}

	return fmt.Errorf("no gpu %s:%d: %s has %d device(s)", backend, number, backend, len(devices))
}

// backendDevices lists the devices of the backend with the given name, which must be
// registered, available and have at least one device.
func (s *resolution) backendDevices(ctx context.Context, term, backend string) ([]Device, error) {
	for _, provider := range s.registry.providers {
		if string(provider.Backend()) != backend {
			continue
		}

		devices, err := s.list(ctx, provider)
		if err != nil {
			return nil, fmt.Errorf("no %s gpu: %w", backend, err)
		}

		if len(devices) == 0 {
			return nil, fmt.Errorf("no %s gpu: %w", backend, errNoDevice)
		}

		return devices, nil
	}

	return nil, fmt.Errorf("unknown gpu %q", term)
}

func isNVIDIA(info Info) bool {
	return strings.Contains(strings.ToLower(info.Vendor), "nvidia")
}
