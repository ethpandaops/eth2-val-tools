package cli

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
)

const (
	// selftestDepth is the depth of the tree --selftest hashes: deep enough to run
	// the subtree and the reduce kernels of every backend, and hashed in no time.
	selftestDepth = 14

	// noGPUFound is what the devices command prints when it lists no device.
	noGPUFound = "no gpu found, the cpu is used"

	selftestOK = "ok"

	// columnGap separates the columns of the device list.
	columnGap = "  "

	mebibyte = 1 << 20
)

// devicesOptions are the flags of the devices command.
type devicesOptions struct {
	selftest bool
}

// newDevicesCmd creates the devices command, which lists the GPUs pq-keys can hash
// VRF trees on and the backends that cannot be used. registry provides the GPUs.
func newDevicesCmd(log logrus.FieldLogger, registry func() gpu.Registry) *cobra.Command {
	var opts devicesOptions

	cmd := &cobra.Command{
		Use: "devices",
		Short: "List the GPUs pq-keys can hash VRF trees on, by the names its --gpu flag " +
			"takes, and the GPU backends that cannot be used.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runDevices(cmd.Context(), log.WithField("command", "devices"),
				registry(), cmd.OutOrStdout(), &opts)
		},
	}

	cmd.Flags().BoolVar(&opts.selftest, "selftest", false,
		"Open every GPU and hash a small VRF tree on it, which is checked against the cpu.")

	return cmd
}

func runDevices(
	ctx context.Context, log logrus.FieldLogger, registry gpu.Registry, out io.Writer,
	opts *devicesOptions,
) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	devices, unavailable := registry.List(ctx)

	// A cancelled listing would report the backends as unavailable.
	if err := ctx.Err(); err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"devices":     len(devices),
		"unavailable": len(unavailable),
		"selftest":    opts.selftest,
	}).Debug("listing gpus")

	table := newDeviceTable(devices)
	failed := 0

	var test *selftest

	if opts.selftest && len(devices) > 0 {
		var err error

		test, err = newSelftest(ctx)
		if err != nil {
			return err
		}
	}

	for _, device := range devices {
		status := ""

		if test != nil {
			status = selftestOK

			if err := test.run(ctx, log, device); err != nil {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return ctxErr
				}

				status = "error: " + err.Error()
				failed++
			}
		}

		if _, err := fmt.Fprintln(out, table.row(device.Info(), status)); err != nil {
			return fmt.Errorf("failed to write output: %w", err)
		}
	}

	for _, backend := range sortedBackends(unavailable) {
		if _, err := fmt.Fprintf(out, "no %s gpu: %v\n", backend, unavailable[backend]); err != nil {
			return fmt.Errorf("failed to write output: %w", err)
		}
	}

	if len(devices) == 0 {
		if _, err := fmt.Fprintln(out, noGPUFound); err != nil {
			return fmt.Errorf("failed to write output: %w", err)
		}
	}

	if failed > 0 {
		return fmt.Errorf("the selftest failed on %d of %d gpu(s)", failed, len(devices))
	}

	return nil
}

// sortedBackends returns the backends of unavailable in the order of the registry,
// followed by any other backend by name.
func sortedBackends(unavailable map[gpu.Backend]error) []gpu.Backend {
	order := backendOrder()
	backends := make([]gpu.Backend, 0, len(unavailable))

	for _, backend := range order {
		if _, ok := unavailable[backend]; ok {
			backends = append(backends, backend)
		}
	}

	others := make([]gpu.Backend, 0, len(unavailable))

	for backend := range unavailable {
		if !slices.Contains(order, backend) {
			others = append(others, backend)
		}
	}

	slices.Sort(others)

	return append(backends, others...)
}

// deviceTable formats the lines of the device list with aligned columns: the ID, the
// name, the memory if any device reports one, and the selftest status if there is one.
type deviceTable struct {
	idWidth     int
	nameWidth   int
	memoryWidth int
}

// newDeviceTable sizes the columns for devices.
func newDeviceTable(devices []gpu.Device) *deviceTable {
	table := &deviceTable{}

	for _, device := range devices {
		info := device.Info()

		table.idWidth = max(table.idWidth, len(info.ID()))
		table.nameWidth = max(table.nameWidth, len(info.Name))
		table.memoryWidth = max(table.memoryWidth, len(memoryText(info)))
	}

	return table
}

// row returns the line of a device without trailing spaces. The status column is
// left out when status is empty.
func (t *deviceTable) row(info gpu.Info, status string) string {
	var line strings.Builder

	fmt.Fprintf(&line, "%-*s%s%-*s", t.idWidth, info.ID(), columnGap, t.nameWidth, info.Name)

	if t.memoryWidth > 0 {
		fmt.Fprintf(&line, "%s%*s", columnGap, t.memoryWidth, memoryText(info))
	}

	if status != "" {
		line.WriteString(columnGap + status)
	}

	return strings.TrimRight(line.String(), " ")
}

// memoryText is the memory column of a device: "" when the backend does not know it.
func memoryText(info gpu.Info) string {
	if info.Memory == 0 {
		return ""
	}

	return fmt.Sprintf("%d MiB", info.Memory/mebibyte)
}

// selftest is the tree the selftest hashes on every device, and its root as the CPU
// hashes it.
type selftest struct {
	seed [32]byte
	root [32]byte
}

// newSelftest hashes the selftest tree on the CPU.
func newSelftest(ctx context.Context) (*selftest, error) {
	test := &selftest{}

	// Any seed does: this one has no two equal bytes.
	for i := range test.seed {
		test.seed[i] = byte(i + 1)
	}

	state, err := vrf.ComputeState(ctx, test.seed, selftestDepth)
	if err != nil {
		return nil, err
	}

	test.root = state.Root

	return test, nil
}

// run opens device with the defaults of its backend, hashes the selftest tree on it
// and closes it. The device hasher verifies the first subtree and the path to the
// root against the CPU; on top of that the root must be the one the CPU hashed.
func (s *selftest) run(ctx context.Context, log logrus.FieldLogger, device gpu.Device) (err error) {
	worker, err := device.Open(ctx, log, gpu.Options{})
	if err != nil {
		return fmt.Errorf("failed to open the gpu: %w", err)
	}

	hasher := vrf.NewDeviceHasher(worker)

	defer func() {
		if closeErr := hasher.Close(); closeErr != nil && err == nil {
			err = fmt.Errorf("failed to close the gpu: %w", closeErr)
		}
	}()

	state, err := hasher.TreeState(ctx, s.seed, selftestDepth)
	if err != nil {
		return err
	}

	if state.Root != s.root {
		return fmt.Errorf("gpu hashed the tree to %x, cpu to %x", state.Root, s.root)
	}

	return nil
}
