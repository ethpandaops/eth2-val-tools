package cli

import (
	"context"
	"fmt"
	"runtime"

	"github.com/pkg/profile"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/keystore"
	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
	"github.com/ethpandaops/eth2-val-tools/internal/walletdir"
)

const (
	// defaultOutLoc is the default output directory of the commands that write keys.
	defaultOutLoc = "assigned_data"
	// maxDefaultKeystoreWorkers caps the default of --max-parallel of keystores.
	maxDefaultKeystoreWorkers = 10
)

// keystoresOptions are the flags of the keystores command.
type keystoresOptions struct {
	accounts       accountRange
	sourceMnemonic string
	outLoc         string
	prysmPass      string
	insecure       bool
	maxParallel    int
	pprof          bool
}

// defaultKeystoreWorkers is the default of --max-parallel of keystores: half the
// CPUs, at least one and at most ten.
func defaultKeystoreWorkers() int {
	return min(max(runtime.NumCPU()/2, 1), maxDefaultKeystoreWorkers)
}

// newKeystoresCmd creates the keystores command, which writes the keystores of a
// range of validators in the layouts of all supported clients.
func newKeystoresCmd(log logrus.FieldLogger) *cobra.Command {
	var opts keystoresOptions

	cmd := &cobra.Command{
		Use:   "keystores",
		Short: "Build range of keystores for any target format",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runKeystores(cmd.Context(), log.WithField("command", "keystores"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.BoolVar(&opts.pprof, "pprof", false, "Run performance profiling.")
	flags.IntVar(&opts.maxParallel, "max-parallel", defaultKeystoreWorkers(), maxParallelUsage)
	flags.StringVar(&opts.prysmPass, "prysm-pass", "",
		"Password for all-accounts keystore file (Prysm only)")
	flags.StringVar(&opts.outLoc, "out-loc", defaultOutLoc,
		"Path of the output data for the host, where wallets, keys, secrets dir, etc. "+
			"are written")
	flags.StringVar(&opts.sourceMnemonic, "source-mnemonic", "",
		"The validators mnemonic to source account keys from.")
	opts.accounts.register(flags, nounValidatorIndex)
	flags.BoolVar(&opts.insecure, "insecure", false,
		"Enable to output insecure keystores (faster generation, ONLY for ephemeral "+
			"private testnets")

	return cmd
}

func runKeystores(ctx context.Context, log logrus.FieldLogger, opts *keystoresOptions) error {
	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	if err := opts.accounts.validate(); err != nil {
		return err
	}

	if opts.pprof {
		// Writes cpu.pprof to the current directory.
		prof := profile.Start(profile.NoShutdownHook, profile.ProfilePath("."),
			profile.CPUProfile)
		defer prof.Stop()
	}

	log.WithFields(logrus.Fields{
		"source_min":   opts.accounts.min,
		"source_max":   opts.accounts.max,
		"max_parallel": opts.maxParallel,
		"insecure":     opts.insecure,
	}).Debug("deriving validator keys")

	entries, err := keystoreEntries(ctx, opts)
	if err != nil {
		return fmt.Errorf("failed to assign validators: %w", err)
	}

	writer := walletdir.NewWriter(log, walletdir.Config{
		MaxParallel:   opts.maxParallel,
		PrysmPassword: opts.prysmPass,
	})

	if err := writer.Write(ctx, opts.outLoc, entries); err != nil {
		return fmt.Errorf("failed to write output: %w", err)
	}

	return nil
}

// keystoreEntries derives the signing keys of the account range and gives each a
// keystore entry with a new passphrase, in account order.
func keystoreEntries(ctx context.Context, opts *keystoresOptions) ([]*keystore.Entry, error) {
	seed, err := mnemonic.Seed(opts.sourceMnemonic, "")
	if err != nil {
		return nil, err
	}

	keys, err := blskey.DeriveRange(ctx, seed, opts.accounts.min, opts.accounts.max,
		opts.maxParallel, blskey.SigningPath)
	if err != nil {
		return nil, err
	}

	entries := make([]*keystore.Entry, 0, len(keys))

	for _, key := range keys {
		entry, err := keystore.NewEntry(key.Secret, key.Pubkey, opts.insecure)
		if err != nil {
			return nil, fmt.Errorf(
				"failed to import account with pubkey %x into output wallet: %w",
				key.Pubkey, err)
		}

		entries = append(entries, entry)
	}

	return entries, nil
}
