package cli

import (
	"context"
	"fmt"

	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/deposit"
)

// depositDataOptions are the flags of the deposit-data command.
type depositDataOptions struct {
	accounts            accountRange
	validatorsMnemonic  string
	withdrawalsMnemonic string
	withdrawalAddress   string
	credentialsType     string
	amountGwei          uint64
	forkVersion         string
	asJSONList          bool
	maxParallel         int
}

// depositCredentials gives the withdrawal credentials of an account.
type depositCredentials func(account uint64) ([32]byte, error)

// newDepositDataCmd creates the deposit-data command, which prints signed deposit data
// for a range of validators.
func newDepositDataCmd(log logrus.FieldLogger) *cobra.Command {
	var opts depositDataOptions

	cmd := &cobra.Command{
		Use: "deposit-data",
		Short: "Create deposit data for the given range of validators with configurable " +
			"withdrawal credentials. 1 json-encoded deposit data per line.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runDepositData(cmd, log.WithField("command", "deposit-data"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.validatorsMnemonic, "validators-mnemonic", "",
		"Mnemonic to use for validators.")
	flags.StringVar(&opts.withdrawalsMnemonic, "withdrawals-mnemonic", "",
		"Mnemonic to use for BLS withdrawal creds. Only required for 0x00 withdrawal "+
			"credentials.")
	flags.StringVar(&opts.withdrawalAddress, "withdrawal-address", "",
		"Withdrawal address for 0x01, 0x02, and 0xb0 withdrawal credentials. Hex encoded "+
			"with prefix.")
	flags.StringVar(&opts.credentialsType, "withdrawal-credentials-type",
		deposit.CredentialBLS.String(),
		"Type of withdrawal credentials: 0x00 (BLS), 0x01 (execution address), 0x02 "+
			"(compounding), or 0xb0 (builder)")
	opts.accounts.register(flags, nounValidatorIndex)
	flags.Uint64Var(&opts.amountGwei, "amount", deposit.DefaultAmountGwei,
		"Amount to deposit, in Gwei")
	flags.StringVar(&opts.forkVersion, "fork-version", "", "Fork version, e.g. 0x11223344")
	flags.BoolVar(&opts.asJSONList, "as-json-list", false, asJSONListUsage)
	registerMaxParallel(flags, &opts.maxParallel)

	return cmd
}

func runDepositData(cmd *cobra.Command, log logrus.FieldLogger, opts *depositDataOptions) error {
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

	validatorSeed, err := mnemonicSeed("bad validator mnemonic", opts.validatorsMnemonic, "")
	if err != nil {
		return err
	}

	credentials, err := opts.credentials()
	if err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"source_min":       opts.accounts.min,
		"source_max":       opts.accounts.max,
		"max_parallel":     opts.maxParallel,
		"credentials_type": opts.credentialsType,
		"amount_gwei":      opts.amountGwei,
	}).Debug("building deposit data")

	out := newLineWriter(cmd.OutOrStdout(), opts.asJSONList, opts.accounts.count())

	err = orderedRange(cmd.Context(), opts.accounts.min, opts.accounts.max, opts.maxParallel,
		func(_ context.Context, account uint64) (*deposit.Data, error) {
			key, err := blskey.DeriveSigning(validatorSeed, account)
			if err != nil {
				return nil, err
			}

			creds, err := credentials(account)
			if err != nil {
				return nil, err
			}

			return deposit.Build(key, creds, opts.amountGwei, forkVersion)
		},
		func(_ uint64, data *deposit.Data) error {
			return out.Write(data)
		})
	if err != nil {
		return err
	}

	return out.Close()
}

// credentials validates the withdrawal flags and returns how the withdrawal
// credentials of an account are made: from its BLS withdrawal key for type 0x00, from
// the withdrawal address, which is the same for every account, for the other types.
func (o *depositDataOptions) credentials() (depositCredentials, error) {
	credentialsType, err := deposit.ParseCredentialType(o.credentialsType)
	if err != nil {
		return nil, err
	}

	if !credentialsType.NeedsAddress() {
		if o.withdrawalsMnemonic == "" {
			return nil, fmt.Errorf("withdrawals-mnemonic is required for %s withdrawal credentials",
				credentialsType)
		}

		withdrawalSeed, err := mnemonicSeed("bad withdrawal mnemonic", o.withdrawalsMnemonic, "")
		if err != nil {
			return nil, err
		}

		return func(account uint64) ([32]byte, error) {
			key, err := blskey.DeriveWithdrawal(withdrawalSeed, account)
			if err != nil {
				return [32]byte{}, err
			}

			return deposit.BLSCredentials(phase0.BLSPubKey(key.Pubkey)), nil
		}, nil
	}

	if o.withdrawalAddress == "" {
		return nil, fmt.Errorf("withdrawal-address is required when using %s withdrawal credentials",
			credentialsType)
	}

	address, err := parseAddress(o.withdrawalAddress)
	if err != nil {
		return nil, fmt.Errorf("cannot decode withdrawal address: %w", err)
	}

	creds, err := deposit.AddressCredentials(credentialsType, address)
	if err != nil {
		return nil, err
	}

	return func(uint64) ([32]byte, error) {
		return creds, nil
	}, nil
}
