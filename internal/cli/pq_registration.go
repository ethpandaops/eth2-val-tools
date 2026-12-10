package cli

import (
	"context"
	"encoding/hex"
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/leanvrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/registration"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// eip8483VRFDataBytes is the length of the VRF data of a validator in EIP-8483.
const eip8483VRFDataBytes = 32

// pqRegistrationOptions are the flags of the pq-registration command.
type pqRegistrationOptions struct {
	accounts     accountRange
	mnemonic     string
	passphrase   string
	blsMnemonic  string
	chainID      uint64
	role         string
	xmssLeaves   string
	vrfSlots     string
	vrfDataBytes int
	maxParallel  int
	asJSONList   bool
}

// pqRegistrationOutput is one line of pq-registration output. Builders have no VRF data.
type pqRegistrationOutput struct {
	Account    uint64 `json:"account"`
	Path       string `json:"path"`
	BLSPubkey  string `json:"bls_pubkey"`
	XMSSPubkey string `json:"xmss_pubkey"`
	VRFData    string `json:"vrf_data,omitempty"`
	PQData     string `json:"pq_data"`
	Signature  string `json:"signature"`
	Calldata   string `json:"calldata"`
}

// newPQRegistrationCmd creates the pq-registration command, which prints the EIP-8483
// registration requests of a range of accounts.
func newPQRegistrationCmd(log logrus.FieldLogger) *cobra.Command {
	var opts pqRegistrationOptions

	cmd := &cobra.Command{
		Use: "pq-registration",
		Short: "Create the EIP-8483 post-quantum registration requests of a range of " +
			"accounts: the leanXMSS public key, the VRF data of validators, the proof of " +
			"possession and the calldata for the registration contract. 1 json-encoded " +
			"entry per line.",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPQRegistration(cmd, log.WithField("command", "pq-registration"), &opts)
		},
	}

	flags := cmd.Flags()
	flags.StringVar(&opts.mnemonic, "mnemonic", "",
		"Mnemonic to derive the post-quantum seeds from.")
	flags.StringVar(&opts.passphrase, "passphrase", "",
		"Optional BIP-39 passphrase of the mnemonic.")
	flags.StringVar(&opts.blsMnemonic, "bls-mnemonic", "",
		"Mnemonic of the BLS keys the registrations are for, account by account. "+
			"Defaults to --mnemonic without its passphrase.")
	flags.Uint64Var(&opts.chainID, "chain-id", 0,
		"EIP-155 chain ID of the network: the chain level of the ERC-8517 paths, and the "+
			"chain the proofs of possession are bound to.")
	flags.StringVar(&opts.role, "role", erc8517.RoleValidator.String(),
		"Role of the accounts: validator or builder. Builders register no VRF data.")
	opts.accounts.register(flags, nounAccountIndex)
	flags.StringVar(&opts.xmssLeaves, xmssLeavesFlag, "",
		xmssLeavesUsage+" The proof of possession is signed at leaf 0, which the range contains.")
	flags.StringVar(&opts.vrfSlots, vrfSlotsFlag, "", vrfSlotsUsage)
	flags.IntVar(&opts.vrfDataBytes, "vrf-data-bytes", eip8483VRFDataBytes,
		fmt.Sprintf("Bytes of VRF data in the material of a validator: the first bytes of "+
			"its VRF root. %d is EIP-8483, %d is the whole root.",
			eip8483VRFDataBytes, leanvrf.RootSize))
	registerMaxParallel(flags, &opts.maxParallel)
	flags.BoolVar(&opts.asJSONList, "as-json-list", false, asJSONListUsage)

	// The flags were just defined, which is all these calls can fail on.
	_ = cmd.MarkFlagRequired("chain-id")
	_ = cmd.MarkFlagRequired(xmssLeavesFlag)

	return cmd
}

func runPQRegistration(
	cmd *cobra.Command, log logrus.FieldLogger, opts *pqRegistrationOptions,
) error {
	if !xmss.Supported {
		return xmss.ErrUnsupported
	}

	if err := opts.accounts.validate(); err != nil {
		return err
	}

	if err := validateMaxParallel(opts.maxParallel); err != nil {
		return err
	}

	role, err := erc8517.ParseRole(opts.role)
	if err != nil {
		return fmt.Errorf("bad role: %w", err)
	}

	leaves, err := parseRangeFlag(cmd.Flags(), xmssLeavesFlag, opts.xmssLeaves)
	if err != nil {
		return err
	}

	if !leaves.Contains(registration.ProofLeaf) {
		return fmt.Errorf("bad --%s: the proof of possession is signed at leaf %d, which %s does not contain",
			xmssLeavesFlag, registration.ProofLeaf, leaves)
	}

	var slots xmss.Range

	if role == erc8517.RoleValidator {
		if slots, err = parseRangeFlag(cmd.Flags(), vrfSlotsFlag, opts.vrfSlots); err != nil {
			return err
		}

		if opts.vrfDataBytes < 1 || opts.vrfDataBytes > leanvrf.RootSize {
			return fmt.Errorf("bad --vrf-data-bytes %d: must be between 1 and %d",
				opts.vrfDataBytes, leanvrf.RootSize)
		}
	}

	seed, err := mnemonicSeed("bad mnemonic", opts.mnemonic, opts.passphrase)
	if err != nil {
		return err
	}

	blsWords := opts.blsMnemonic
	if blsWords == "" {
		blsWords = opts.mnemonic
	}

	blsSeed, err := mnemonicSeed("bad bls mnemonic", blsWords, "")
	if err != nil {
		return err
	}

	log.WithFields(logrus.Fields{
		"source_min":  opts.accounts.min,
		"source_max":  opts.accounts.max,
		"chain_id":    opts.chainID,
		"role":        role.String(),
		"xmss_leaves": leaves.String(),
	}).Debug("creating post-quantum registration requests")

	out := newLineWriter(cmd.OutOrStdout(), opts.asJSONList, opts.accounts.count())

	err = orderedRange(cmd.Context(), opts.accounts.min, opts.accounts.max, opts.maxParallel,
		func(_ context.Context, account uint64) (*pqRegistrationOutput, error) {
			return opts.request(seed, blsSeed, role, account, leaves, slots)
		},
		func(_ uint64, entry *pqRegistrationOutput) error {
			return out.Write(entry)
		})
	if err != nil {
		return err
	}

	return out.Close()
}

// request builds the registration request of one account.
func (o *pqRegistrationOptions) request(
	seed, blsSeed []byte, role erc8517.Role, account uint64, leaves, slots xmss.Range,
) (*pqRegistrationOutput, error) {
	seeds, err := erc8517.Derive(seed, o.chainID, role, account)
	if err != nil {
		return nil, err
	}

	blsKey, err := blskey.DeriveSigning(blsSeed, account)
	if err != nil {
		return nil, err
	}

	var vrfData []byte

	if seeds.VRF != nil {
		if vrfData, err = registration.VRFData(*seeds.VRF, slots, o.vrfDataBytes); err != nil {
			return nil, fmt.Errorf("failed to build the VRF key of account %d: %w", account, err)
		}
	}

	request, err := registration.New(o.chainID, blsKey.Pubkey, seeds.XMSS, leaves, vrfData)
	if err != nil {
		return nil, fmt.Errorf("failed to build the registration of account %d: %w", account, err)
	}

	entry := &pqRegistrationOutput{
		Account:    account,
		Path:       seeds.Path,
		BLSPubkey:  hexPrefix + hex.EncodeToString(request.BLSPubkey[:]),
		XMSSPubkey: hexPrefix + hex.EncodeToString(request.PQData[:xmss.PublicKeySize]),
		PQData:     hexPrefix + hex.EncodeToString(request.PQData),
		Signature:  hexPrefix + hex.EncodeToString(request.Signature[:]),
		Calldata:   hexPrefix + hex.EncodeToString(request.Calldata()),
	}

	if vrfData != nil {
		entry.VRFData = hexPrefix + hex.EncodeToString(vrfData)
	}

	return entry, nil
}
