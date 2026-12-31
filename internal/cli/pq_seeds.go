package cli

import (
	"encoding/hex"
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
)

// pqSeedsOptions are the flags of the pq-seeds command.
type pqSeedsOptions struct {
	accounts   accountRange
	mnemonic   string
	passphrase string
	chainID    uint64
	generation uint64
	role       string
	asJSONList bool
}

// pqSeedsOutput is one line of pq-seeds output. Builders have no VRF seed.
type pqSeedsOutput struct {
	Path        string `json:"path"`
	AccountSeed string `json:"account_seed"`
	XMSSSeed    string `json:"xmss_seed"`
	VRFSeed     string `json:"vrf_seed,omitempty"`
}

// newPQSeedsCmd creates the pq-seeds command, which prints the ERC-8517 seeds of a
// range of accounts.
func newPQSeedsCmd(log logrus.FieldLogger) *cobra.Command {
	var opts pqSeedsOptions

	cmd := &cobra.Command{
		Use: "pq-seeds",
		Short: "Derive ERC-8517 post-quantum seeds (account seed, leanXMSS seed, VRF seed) " +
			"for the given range of accounts. 1 json-encoded entry per line.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPQSeeds(cmd, log.WithField("command", "pq-seeds"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.mnemonic, "mnemonic", "",
		"Mnemonic to derive the post-quantum seeds from.")
	flags.StringVar(&opts.passphrase, "passphrase", "",
		"Optional BIP-39 passphrase of the mnemonic.")
	flags.Uint64Var(&opts.generation, "generation", 0, generationUsage)
	flags.Uint64Var(&opts.chainID, "chain-id", 0,
		"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 "+
			"for mainnet.")
	flags.StringVar(&opts.role, "role", erc8517.RoleValidator.String(),
		"Role of the accounts: validator or builder. Builders have no VRF seed.")
	opts.accounts.register(flags, nounAccountIndex)
	flags.BoolVar(&opts.asJSONList, "as-json-list", false, asJSONListUsage)

	// The flag was just defined, which is all MarkFlagRequired can fail on.
	_ = cmd.MarkFlagRequired("chain-id")

	return cmd
}

func runPQSeeds(cmd *cobra.Command, log logrus.FieldLogger, opts *pqSeedsOptions) error {
	if err := erc8517.ValidateGeneration(opts.generation); err != nil {
		return err
	}
	if err := opts.accounts.validate(); err != nil {
		return err
	}

	role, err := erc8517.ParseRole(opts.role)
	if err != nil {
		return fmt.Errorf("bad role: %w", err)
	}

	seed, err := pqMnemonicSeed(opts.mnemonic, opts.passphrase)
	if err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"source_min": opts.accounts.min,
		"source_max": opts.accounts.max,
		"chain_id":   opts.chainID,
		"role":       role.String(),
	}).Debug("deriving post-quantum seeds")

	ctx := cmd.Context()
	out := newLineWriter(cmd.OutOrStdout(), opts.asJSONList, opts.accounts.count())

	for account := opts.accounts.min; account < opts.accounts.max; account++ {
		if err := ctx.Err(); err != nil {
			return err
		}

		seeds, err := erc8517.Derive(seed, opts.chainID, role, account, opts.generation)
		if err != nil {
			return err
		}

		entry := pqSeedsOutput{
			Path:        seeds.Path,
			AccountSeed: hexPrefix + hex.EncodeToString(seeds.Account[:]),
			XMSSSeed:    hexPrefix + hex.EncodeToString(seeds.XMSS[:]),
		}

		if seeds.VRF != nil {
			entry.VRFSeed = hexPrefix + hex.EncodeToString(seeds.VRF[:])
		}

		if err := out.Write(&entry); err != nil {
			return err
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	return out.Close()
}
