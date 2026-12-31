package cli

import (
	"context"
	"fmt"
	"runtime"
	"strings"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// pqKeysWarning is printed before keys are built over a full range.
const pqKeysWarning = `
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  WARNING: KEYS OVER A FULL RANGE TAKE A LONG TIME                          !!
!!                                                                            !!
!!  A leanXMSS key over all 2^32 leaves takes minutes on a fast gpu, hours    !!
!!  on a slow one, and more than a day on one core of a machine without gpu.  !!
!!  A VRF key over all 2^32 slots takes seconds on a gpu and minutes on all   !!
!!  cores of a fast machine.                                                  !!
!!  Keys of a testnet are built over a range: --xmss-leaves and --vrf-slots.  !!
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
`

// Names and help texts of the range flags.
const (
	xmssLeavesFlag  = "xmss-leaves"
	vrfSlotsFlag    = "vrf-slots"
	xmssLeavesUsage = "Leaves the leanXMSS keys are built over: 0:last (2^b leaves), " +
		"or full. The public key of an account depends on the range: use the range of the " +
		"network. full uses the default lifetime: minutes per account on a fast GPU, " +
		"more than a day per account without one."
	vrfSlotsUsage = "Slots the VRF keys of validators are built over: first:last, both " +
		"included, or full. The VRF root of an account depends on the range: use the range " +
		"of the network. full uses the default lifetime and hashes 2^32 slots per " +
		"account."
)

// The --gpu values that take whatever GPU works: see lenientSelector.
const (
	gpuSelectorAuto = "auto"
	gpuSelectorAll  = "all"
)

// pqKeysOptions are the flags of the pq-keys command.
type pqKeysOptions struct {
	accounts         accountRange
	mnemonic         string
	passphrase       string
	chainID          uint64
	generation       uint64
	devnetPruning    bool
	role             string
	outLoc           string
	vrf              bool
	keystores        bool
	xmssCache        bool
	maxParallel      int
	gpu              string
	gpuSubtreeHeight int
}

// newPQKeysCmd creates the pq-keys command, which generates the post-quantum keys of
// a range of accounts. registry provides the GPUs the keys are hashed on.
func newPQKeysCmd(log logrus.FieldLogger, registry func() gpu.Registry) *cobra.Command {
	var opts pqKeysOptions

	cmd := &cobra.Command{
		Use: "pq-keys",
		Short: "Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, " +
			"leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range " +
			"of leanXMSS leaves and a range of VRF slots.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPQKeys(cmd, log.WithField("command", "pq-keys"), registry, &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.mnemonic, "mnemonic", "",
		"Mnemonic to derive the post-quantum seeds from.")
	flags.StringVar(&opts.passphrase, "passphrase", "",
		"Optional BIP-39 passphrase of the mnemonic.")
	flags.BoolVar(&opts.devnetPruning, "devnet-pruning", false, devnetPruningUsage)
	flags.Uint64Var(&opts.generation, "generation", 0, generationUsage)
	flags.Uint64Var(&opts.chainID, "chain-id", 0,
		"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 "+
			"for mainnet.")
	flags.StringVar(&opts.role, "role", erc8517.RoleValidator.String(),
		"Role of the accounts: validator or builder. Builders have no VRF key.")
	opts.accounts.register(flags, nounAccountIndex)
	flags.StringVar(&opts.outLoc, "out-loc", defaultOutLoc,
		"Path of the output data: the key files, and the keys and secrets dirs of the "+
			"keystores. An existing output is completed, not overwritten.")
	xmssRange.register(cmd, xmssLeavesUsage)
	flags.BoolVar(&opts.vrf, "vrf", true,
		"Hash the VRF key of every validator, for its VRF root and its VRF cache. "+
			"Disable to generate validator public keys without keystores.")
	vrfRange.register(cmd, vrfSlotsUsage)
	flags.BoolVar(&opts.keystores, "keystores", true,
		"Write ERC-8519 keystores and passwords. Enabled for full trees and supported development ranges when pruning is enabled.")
	flags.BoolVar(&opts.xmssCache, "xmss-cache", true,
		"Write the leanXMSS tree cache of every account, which a validator client loads "+
			"instead of building the key.")
	flags.IntVar(&opts.maxParallel, "max-parallel", runtime.NumCPU(),
		"Maximum number of accounts processed concurrently during CPU leanXMSS generation and keystore export.")
	flags.StringVar(&opts.gpu, "gpu", gpuSelectorAuto,
		"GPUs to hash the leanXMSS and VRF keys on: auto (all GPUs of the first of metal, cuda and "+
			"opencl this machine has, else the cpu), off, all, metal, cuda, opencl, or "+
			"devices like cuda:0,opencl:1 (see the devices command).")
	flags.IntVar(&opts.gpuSubtreeHeight, "gpu-subtree-height", 0,
		"Height of the subtrees each GPU thread hashes on its own, to tune the GPU "+
			"throughput: 10 to 16. 0 is the default of the GPU kind.")

	// The flags were just defined, which is all these calls can fail on.
	_ = flags.MarkHidden("gpu-subtree-height")
	_ = cmd.MarkFlagRequired("chain-id")
	cmd.MarkFlagsOneRequired(xmssRange.interval, xmssRange.lifetime)

	return cmd
}

func runPQKeys(
	cmd *cobra.Command, log logrus.FieldLogger, registry func() gpu.Registry, opts *pqKeysOptions,
) error {
	role, err := erc8517.ParseRole(opts.role)
	if err != nil {
		return fmt.Errorf("bad role: %w", err)
	}

	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	if err := erc8517.ValidateGeneration(opts.generation); err != nil {
		return err
	}
	if err := opts.accounts.validate(); err != nil {
		return err
	}

	if err := opts.validateGPUSubtreeHeight(); err != nil {
		return err
	}

	leaves, err := xmssRange.resolve(cmd.Flags(), nil)
	if err != nil {
		return err
	}

	// Builders have no VRF key: no range is asked for.
	withVRF := opts.vrf && role == erc8517.RoleValidator

	var slots pq.Range

	if withVRF {
		if !vrfRange.specified(cmd.Flags()) {
			return fmt.Errorf("validators need --%s or --%s unless --vrf=false", vrfRange.interval, vrfRange.lifetime)
		}
		if slots, err = vrfRange.resolve(cmd.Flags(), nil); err != nil {
			return err
		}
	}

	seed, err := pqMnemonicSeed(opts.mnemonic, opts.passphrase)
	if err != nil {
		return err
	}

	cfg := keygen.Config{
		Seed:               seed,
		ChainID:            opts.chainID,
		Generation:         opts.generation,
		AllowDevnetPruning: devnetPruningEnabled(cmd.Flags(), opts.devnetPruning, leaves, slots, withVRF),
		Role:               role,
		AccountMin:         opts.accounts.min,
		AccountMax:         opts.accounts.max,
		OutDir:             opts.outLoc,
		Leaves:             leaves,
		VRF:                opts.vrf,
		VRFSlots:           slots,
		Keystores:          opts.keystores,
		XMSSCache:          opts.xmssCache,
		MaxParallel:        opts.maxParallel,
	}

	if !cfg.AllowDevnetPruning && !cmd.Flags().Changed("keystores") && !cfg.CanWriteKeystores() {
		cfg.Keystores = false
	}

	// New does nothing but validate: this reports a flag the generator rejects, or a
	// build that cannot derive leanXMSS keys, before the banner is printed and a GPU
	// is opened.
	if _, err := keygen.New(log, cfg, nil, nil); err != nil {
		return err
	}

	ctx := cmd.Context()
	if err := ctx.Err(); err != nil {
		return err
	}

	fields := logrus.Fields{
		"source_min":  opts.accounts.min,
		"source_max":  opts.accounts.max,
		"chain_id":    opts.chainID,
		"role":        role.String(),
		"out_loc":     opts.outLoc,
		"xmss_leaves": leaves.String(),
	}

	if withVRF {
		fields["vrf_slots"] = slots.String()
	}

	log.WithFields(fields).Debug("generating post-quantum keys")

	if leaves.Full() || (withVRF && slots.Full()) {
		if _, err := fmt.Fprint(cmd.ErrOrStderr(), pqKeysWarning); err != nil {
			return fmt.Errorf("failed to write the warning: %w", err)
		}
	}

	// A GPU hashes the nodes of a leanXMSS key that have all their 1024 leaves in the
	// range. A key without such a node is built on the CPU in no time.
	_, wholeNodes := xmss.WholeNodes(leaves)
	xmssOnGPU := wholeNodes > 0

	var (
		hashers  []vrf.Hasher
		builders []xmss.Builder
	)

	// No GPU is looked for or opened when none would hash anything.
	if withVRF || xmssOnGPU {
		workers, err := openWorkers(ctx, log, registry(), opts.gpu, opts.gpuSubtreeHeight)
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return ctxErr
			}

			return fmt.Errorf("failed to open the gpu: %w", err)
		}

		// The generator closes none of the GPUs it hashes on.
		defer closeWorkers(log, workers)

		for _, worker := range workers {
			if withVRF {
				hashers = append(hashers, vrf.NewDeviceHasher(worker))
			}

			if xmssOnGPU {
				builders = append(builders, xmss.NewDeviceBuilder(worker))
			}
		}

		logHashing(log, "VRF", withVRF, workers)
		logHashing(log, "leanXMSS", xmssOnGPU, workers)
	}

	generator, err := keygen.New(log, cfg, hashers, builders)
	if err != nil {
		return err
	}

	result, err := generator.Run(ctx)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}

		return fmt.Errorf("failed to generate post-quantum keys: %w", err)
	}

	if !cmd.Flags().Changed("keystores") && !cfg.Keystores {
		log.Info("Writing native records only for this tree configuration")
	}
	if _, err := fmt.Fprintln(cmd.OutOrStdout(), result.KeyFile); err != nil {
		return fmt.Errorf("failed to write output: %w", err)
	}

	return nil
}

// validateGPUSubtreeHeight rejects a --gpu-subtree-height no GPU can be opened with.
// Without the check a bad height would only make --gpu auto skip every GPU.
func (o *pqKeysOptions) validateGPUSubtreeHeight() error {
	if o.gpuSubtreeHeight == 0 {
		return nil
	}

	return gpu.ValidateSubtreeHeight(o.gpuSubtreeHeight)
}

// lenientSelector reports whether a --gpu value names no backend and no device, only
// "auto" or "all": the GPUs it selects are a preference, and one that cannot be
// opened is left out. Every other value names what the user wants used.
func lenientSelector(selector string) bool {
	for term := range strings.SplitSeq(selector, ",") {
		switch strings.ToLower(strings.TrimSpace(term)) {
		case gpuSelectorAuto, gpuSelectorAll:
		default:
			return false
		}
	}

	return true
}

// logHashing says where the keys of one kind are hashed, when keys of that kind are
// hashed on a GPU of this run or would be if it had one.
func logHashing(log logrus.FieldLogger, kind string, onGPU bool, workers []gpu.Worker) {
	switch {
	case !onGPU:
	case len(workers) > 0:
		log.Infof("hashing %s keys on the gpu (%s)", kind, workerNames(workers))
	default:
		log.Infof("hashing %s keys on the cpu: no gpu in use", kind)
	}
}

// openWorkers resolves a --gpu value and opens a worker on every GPU it selects. No
// worker means that the keys are hashed on the CPU. A GPU that cannot be opened is an
// error when the selector names a backend or a device, and is skipped with a warning
// for "auto" and "all". On an error no GPU is left open; otherwise the caller closes
// the workers.
func openWorkers(
	ctx context.Context, log logrus.FieldLogger, registry gpu.Registry,
	selector string, subtreeHeight int,
) ([]gpu.Worker, error) {
	devices, err := registry.Resolve(ctx, selector)
	if err != nil {
		return nil, err
	}

	lenient := lenientSelector(selector)
	workers := make([]gpu.Worker, 0, len(devices))

	for _, device := range devices {
		id := device.Info().ID()

		worker, err := device.Open(ctx, log, gpu.Options{SubtreeHeight: subtreeHeight})
		if err == nil {
			workers = append(workers, worker)

			continue
		}

		// A cancelled run is not a GPU to skip.
		if ctxErr := ctx.Err(); ctxErr != nil || !lenient {
			closeWorkers(log, workers)

			if ctxErr != nil {
				return nil, ctxErr
			}

			return nil, fmt.Errorf("%s: %w", id, err)
		}

		log.WithError(err).WithField("device", id).
			Warnf("not using %s (%s): failed to open it", id, device.Info().Name)
	}

	return workers, nil
}

// workerName is the name of the GPU of a worker for log lines, as its hasher and its
// builder name it.
func workerName(worker gpu.Worker) string {
	info := worker.Info()

	return info.ID() + " (" + info.Name + ")"
}

// closeWorkers closes the GPU workers.
func closeWorkers(log logrus.FieldLogger, workers []gpu.Worker) {
	for _, worker := range workers {
		if err := worker.Close(); err != nil {
			log.WithError(err).Warnf("failed to close %s", workerName(worker))
		}
	}
}

// workerNames joins the names of the GPUs of workers for a log line.
func workerNames(workers []gpu.Worker) string {
	names := make([]string, 0, len(workers))

	for _, worker := range workers {
		names = append(names, workerName(worker))
	}

	return strings.Join(names, ", ")
}
