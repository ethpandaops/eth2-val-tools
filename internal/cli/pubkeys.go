package cli

import (
	"context"
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
)

// pubkeysOptions are the flags of the pubkeys command.
type pubkeysOptions struct {
	accounts           accountRange
	validatorsMnemonic string
	maxParallel        int
}

// newPubkeysCmd creates the pubkeys command, which prints the public keys of a range
// of validators.
func newPubkeysCmd(log logrus.FieldLogger) *cobra.Command {
	var opts pubkeysOptions

	cmd := &cobra.Command{
		Use: "pubkeys",
		Short: "List pubkeys of the given range of validators. Output encoded as one " +
			"pubkey per line.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPubkeys(cmd, log.WithField("command", "pubkeys"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.validatorsMnemonic, "validators-mnemonic", "",
		"Mnemonic to use for validators.")
	opts.accounts.register(flags, nounValidatorIndex)
	registerMaxParallel(flags, &opts.maxParallel)

	return cmd
}

func runPubkeys(cmd *cobra.Command, log logrus.FieldLogger, opts *pubkeysOptions) error {
	if err := opts.accounts.validate(); err != nil {
		return err
	}

	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	seed, err := mnemonicSeed("bad validator mnemonic", opts.validatorsMnemonic, "")
	if err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"source_min":   opts.accounts.min,
		"source_max":   opts.accounts.max,
		"max_parallel": opts.maxParallel,
	}).Debug("deriving validator public keys")

	out := cmd.OutOrStdout()

	return orderedRange(cmd.Context(), opts.accounts.min, opts.accounts.max, opts.maxParallel,
		func(_ context.Context, account uint64) (string, error) {
			key, err := blskey.DeriveSigning(seed, account)
			if err != nil {
				return "", err
			}

			return key.PubkeyHex(), nil
		},
		func(_ uint64, pubkey string) error {
			if _, err := fmt.Fprintln(out, pubkey); err != nil {
				return fmt.Errorf("failed to write output: %w", err)
			}

			return nil
		})
}
