package cli

import (
	"context"
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/capella"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blschange"
	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
)

// blsAddressChangeOptions are the flags of the bls-address-change command.
type blsAddressChangeOptions struct {
	accounts              accountRange
	withdrawalsMnemonic   string
	genesisValidatorsRoot string
	executionAddress      string
	forkVersion           string
	asJSONList            bool
	maxParallel           int
}

// newBLSAddressChangeCmd creates the bls-address-change command, which prints signed
// BLS-to-execution-change messages for a range of validators.
func newBLSAddressChangeCmd(log logrus.FieldLogger) *cobra.Command {
	var opts blsAddressChangeOptions

	cmd := &cobra.Command{
		Use: "bls-address-change",
		Short: "Create signed BLS to execution address change messages for the given " +
			"range of validators. 1 json-encoded message per line.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runBLSAddressChange(cmd, log.WithField("command", "bls-address-change"),
				&opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.withdrawalsMnemonic, "withdrawals-mnemonic", "",
		"Mnemonic to use for BLS withdrawal creds. Withdrawal accounts are assumed to "+
			"have standard paths relative to validators.")
	opts.accounts.register(flags, nounValidatorIndex)
	flags.StringVar(&opts.genesisValidatorsRoot, "genesis-validators-root", "",
		"Genesis validators root. Hex encoded with prefix.")
	flags.StringVar(&opts.executionAddress, "execution-address", "",
		"Execution address to withdraw to. Hex encoded with prefix.")
	flags.StringVar(&opts.forkVersion, "fork-version", "",
		"Genesis fork version, e.g. 0x11223344")
	flags.BoolVar(&opts.asJSONList, "as-json-list", false, asJSONListUsage)
	registerMaxParallel(flags, &opts.maxParallel)

	return cmd
}

func runBLSAddressChange(
	cmd *cobra.Command,
	log logrus.FieldLogger,
	opts *blsAddressChangeOptions,
) error {
	if err := opts.accounts.validate(); err != nil {
		return err
	}

	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	forkVersion, err := parseForkVersion(opts.forkVersion)
	if err != nil {
		return fmt.Errorf("cannot decode fork version: %w", err)
	}

	address, err := parseAddress(opts.executionAddress)
	if err != nil {
		return fmt.Errorf("cannot decode execution addr: %w", err)
	}

	genesisValidatorsRoot, err := parseRoot(opts.genesisValidatorsRoot)
	if err != nil {
		return fmt.Errorf("cannot decode genesis validators root: %w", err)
	}

	seed, err := mnemonicSeed("bad withdrawal mnemonic", opts.withdrawalsMnemonic, "")
	if err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"source_min":   opts.accounts.min,
		"source_max":   opts.accounts.max,
		"max_parallel": opts.maxParallel,
	}).Debug("signing BLS to execution changes")

	out := newLineWriter(cmd.OutOrStdout(), opts.asJSONList, opts.accounts.count())

	err = orderedRange(cmd.Context(), opts.accounts.min, opts.accounts.max, opts.maxParallel,
		func(_ context.Context, account uint64) (*capella.SignedBLSToExecutionChange, error) {
			key, err := blskey.DeriveWithdrawal(seed, account)
			if err != nil {
				return nil, err
			}

			// The account index is used as the validator index.
			return blschange.Build(key, account, address, forkVersion, genesisValidatorsRoot)
		},
		func(_ uint64, change *capella.SignedBLSToExecutionChange) error {
			// MarshalJSON has a pointer receiver: the pointer is what encodes.
			return out.Write(change)
		})
	if err != nil {
		return err
	}

	return out.Close()
}
