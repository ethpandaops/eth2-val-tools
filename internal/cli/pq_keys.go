package cli

import (
	"fmt"
	"runtime"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// Help texts of the range flags, which pq-keys and pq-registration share.
const (
	xmssLeavesFlag  = "xmss-leaves"
	vrfSlotsFlag    = "vrf-slots"
	xmssLeavesUsage = "Leaves the leanXMSS keys are built over: first:last, both included, " +
		"or full. The public key of an account depends on the range: use the range of the " +
		"network. full is the key of the specification and takes hours per account."
	vrfSlotsUsage = "Slots the VRF keys of validators are built over: first:last, both " +
		"included, or full. The VRF root of an account depends on the range: use the range " +
		"of the network. full hashes 2^32 slots per account."
)

// pqKeysOptions are the flags of the pq-keys command.
type pqKeysOptions struct {
	accounts    accountRange
	mnemonic    string
	passphrase  string
	chainID     uint64
	role        string
	outLoc      string
	xmssLeaves  string
	vrf         bool
	vrfSlots    string
	keystores   bool
	xmssCache   bool
	maxParallel int
}

// newPQKeysCmd creates the pq-keys command, which generates the post-quantum keys of
// a range of accounts.
func newPQKeysCmd(log logrus.FieldLogger) *cobra.Command {
	var opts pqKeysOptions

	cmd := &cobra.Command{
		Use: "pq-keys",
		Short: "Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, " +
			"leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range " +
			"of leanXMSS leaves and a range of VRF slots.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPQKeys(cmd, log.WithField("command", "pq-keys"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.mnemonic, "mnemonic", "",
		"Mnemonic to derive the post-quantum seeds from.")
	flags.StringVar(&opts.passphrase, "passphrase", "",
		"Optional BIP-39 passphrase of the mnemonic.")
	flags.Uint64Var(&opts.chainID, "chain-id", 0,
		"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 "+
			"for mainnet.")
	flags.StringVar(&opts.role, "role", erc8517.RoleValidator.String(),
		"Role of the accounts: validator or builder. Builders have no VRF key.")
	opts.accounts.register(flags, nounAccountIndex)
	flags.StringVar(&opts.outLoc, "out-loc", defaultOutLoc,
		"Path of the output data: the key files, and the keys and secrets dirs of the "+
			"keystores. An existing output is completed, not overwritten.")
	flags.StringVar(&opts.xmssLeaves, xmssLeavesFlag, "", xmssLeavesUsage)
	flags.BoolVar(&opts.vrf, "vrf", true,
		"Build the VRF key of every validator, for its VRF root and its VRF cache. "+
			"Disable to only get public keys and keystores.")
	flags.StringVar(&opts.vrfSlots, vrfSlotsFlag, "", vrfSlotsUsage)
	flags.BoolVar(&opts.keystores, "keystores", true,
		"Write an ERC-8519 keystore and its password for every account.")
	flags.BoolVar(&opts.xmssCache, "xmss-cache", true,
		"Write the leanXMSS tree cache of every account, which a validator client loads "+
			"instead of building the key.")
	// Not registerMaxParallel: the old tool described the flag of this command in
	// its own words.
	flags.IntVar(&opts.maxParallel, "max-parallel", runtime.NumCPU(),
		"Configure maximum number of worker routines deriving public keys.")

	// The flags were just defined, which is all these calls can fail on.
	_ = cmd.MarkFlagRequired("chain-id")
	_ = cmd.MarkFlagRequired(xmssLeavesFlag)

	return cmd
}

// parseRangeFlag parses the value of a range flag, which has no default: a key over
// another range is another key, so the range is always the caller's choice.
func parseRangeFlag(flags *pflag.FlagSet, name, value string) (xmss.Range, error) {
	if !flags.Changed(name) {
		return xmss.Range{}, fmt.Errorf("--%s is not set", name)
	}

	r, err := xmss.ParseRange(value)
	if err != nil {
		return xmss.Range{}, fmt.Errorf("bad --%s: %w", name, err)
	}

	return r, nil
}

func runPQKeys(cmd *cobra.Command, log logrus.FieldLogger, opts *pqKeysOptions) error {
	role, err := erc8517.ParseRole(opts.role)
	if err != nil {
		return fmt.Errorf("bad role: %w", err)
	}

	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	if err := opts.accounts.validate(); err != nil {
		return err
	}

	leaves, err := parseRangeFlag(cmd.Flags(), xmssLeavesFlag, opts.xmssLeaves)
	if err != nil {
		return err
	}

	withVRF := opts.vrf && role == erc8517.RoleValidator

	var slots xmss.Range

	if withVRF {
		if !cmd.Flags().Changed(vrfSlotsFlag) {
			return fmt.Errorf("--%s is not set: validators have a VRF key, give its slots or pass --vrf=false",
				vrfSlotsFlag)
		}

		if slots, err = parseRangeFlag(cmd.Flags(), vrfSlotsFlag, opts.vrfSlots); err != nil {
			return err
		}
	}

	seed, err := mnemonicSeed("bad mnemonic", opts.mnemonic, opts.passphrase)
	if err != nil {
		return err
	}

	cfg := keygen.Config{
		Seed:        seed,
		ChainID:     opts.chainID,
		Role:        role,
		AccountMin:  opts.accounts.min,
		AccountMax:  opts.accounts.max,
		OutDir:      opts.outLoc,
		Leaves:      leaves,
		VRF:         opts.vrf,
		VRFSlots:    slots,
		Keystores:   opts.keystores,
		XMSSCache:   opts.xmssCache,
		MaxParallel: opts.maxParallel,
	}

	generator, err := keygen.New(log, cfg)
	if err != nil {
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
		log.Warn("building keys over a full range: expect hours per account")
	}

	result, err := generator.Run(ctx)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}

		return fmt.Errorf("failed to generate post-quantum keys: %w", err)
	}

	if _, err := fmt.Fprintln(cmd.OutOrStdout(), result.KeyFile); err != nil {
		return fmt.Errorf("failed to write output: %w", err)
	}

	return nil
}
