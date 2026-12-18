package cli

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/blskey"
	"github.com/ethpandaops/eth2-val-tools/internal/pq"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8517"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/keygen"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/registration"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/vrf"
	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

const keysLocFlag = "keys-loc"

// pqRegistrationOptions are the flags of the pq-registration command.
type pqRegistrationOptions struct {
	accounts       accountRange
	mnemonic       string
	passphrase     string
	blsMnemonic    string
	chainID        uint64
	role           string
	xmssLeaves     string
	vrfSlots       string
	keysLoc        string
	sweepThreshold uint16
	maxParallel    int
	asJSONList     bool
}

// pqRegistrationOutput is one line of pq-registration output. Builders have no VRF data.
type pqRegistrationOutput struct {
	Account        uint64  `json:"account"`
	Path           string  `json:"path"`
	BLSPubkey      string  `json:"bls_pubkey"`
	XMSSPubkey     string  `json:"xmss_pubkey"`
	VRFData        string  `json:"vrf_data,omitempty"`
	PQData         string  `json:"pq_data"`
	SweepThreshold *uint16 `json:"sweep_threshold,omitempty"`
	LeafIndex      uint32  `json:"leaf_index"`
	Signature      string  `json:"signature"`
	Calldata       string  `json:"calldata"`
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
			"Defaults to --mnemonic without its passphrase. A post-quantum key must only "+
			"ever be registered for one BLS key: its proof of possession is signed at "+
			"the first leaf of its range, and two proofs for two BLS keys reveal the "+
			"post-quantum key.")
	flags.Uint64Var(&opts.chainID, "chain-id", 0,
		"EIP-155 chain ID of the network: the chain level of the ERC-8517 paths, and the "+
			"chain the proofs of possession are bound to.")
	flags.StringVar(&opts.role, "role", erc8517.RoleValidator.String(),
		"Role of the accounts: validator or builder. Builders register no VRF data.")
	opts.accounts.register(flags, nounAccountIndex)
	flags.StringVar(&opts.keysLoc, keysLocFlag, "",
		"Path of the output of pq-keys (its --out-loc) for these accounts. The keys are "+
			"loaded from it instead of built again, over the ranges they were built over: "+
			"the way to register keys over large ranges.")
	flags.StringVar(&opts.xmssLeaves, xmssLeavesFlag, "",
		xmssLeavesUsage+" The proof of possession is signed at the first leaf of the "+
			"range. Not needed with --"+keysLocFlag+".")
	flags.StringVar(&opts.vrfSlots, vrfSlotsFlag, "",
		vrfSlotsUsage+" Not needed with --"+keysLocFlag+".")
	flags.Uint16Var(&opts.sweepThreshold, "sweep-threshold", 0,
		"Little-endian sweep threshold encoded in validator registration calldata (unused for builders).")
	registerMaxParallel(flags, &opts.maxParallel)
	flags.BoolVar(&opts.asJSONList, "as-json-list", false, asJSONListUsage)

	// The flag was just defined, which is all this call can fail on.
	_ = cmd.MarkFlagRequired("chain-id")

	return cmd
}

// registrationKeys is where the keys of the requests come from: the files of pq-keys,
// or, without them, the seeds, from which they are built over the ranges.
type registrationKeys struct {
	stored *keygen.Stored // nil: the keys are built
	leaves pq.Range
	slots  pq.Range
}

// ranges takes the ranges of the keys from the flags, and with --keys-loc from the
// files, which a flag must not contradict.
func (o *pqRegistrationOptions) ranges(
	cmd *cobra.Command, role erc8517.Role, stored *keygen.Stored,
) (leaves, slots pq.Range, err error) {
	flags := cmd.Flags()
	withVRF := role == erc8517.RoleValidator

	if stored == nil {
		if leaves, err = parseRangeFlag(flags, xmssLeavesFlag, o.xmssLeaves); err != nil {
			return leaves, slots, err
		}

		if withVRF {
			if slots, err = parseRangeFlag(flags, vrfSlotsFlag, o.vrfSlots); err != nil {
				return leaves, slots, err
			}
		}

		return leaves, slots, nil
	}

	leaves = stored.Leaves()

	if flags.Changed(xmssLeavesFlag) {
		given, err := parseRangeFlag(flags, xmssLeavesFlag, o.xmssLeaves)
		if err != nil {
			return leaves, slots, err
		}

		if given != leaves {
			return leaves, slots, fmt.Errorf("--%s is %s, the keys of --%s are over the leaves %s",
				xmssLeavesFlag, given, keysLocFlag, leaves)
		}
	}

	if !withVRF {
		return leaves, slots, nil
	}

	slots, hasVRF := stored.VRFSlots()
	if !hasVRF {
		return leaves, slots, fmt.Errorf("the keys of --%s have no VRF keys: pq-keys ran with --vrf=false",
			keysLocFlag)
	}

	if flags.Changed(vrfSlotsFlag) {
		given, err := parseRangeFlag(flags, vrfSlotsFlag, o.vrfSlots)
		if err != nil {
			return leaves, slots, err
		}

		if given != slots {
			return leaves, slots, fmt.Errorf("--%s is %s, the keys of --%s are over the slots %s",
				vrfSlotsFlag, given, keysLocFlag, slots)
		}
	}

	return leaves, slots, nil
}

func runPQRegistration(
	cmd *cobra.Command, log logrus.FieldLogger, opts *pqRegistrationOptions,
) (err error) {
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

	if opts.blsMnemonic != "" {
		// The tool keeps no record of what a key has signed.
		log.Warn("the proofs of possession are signed at the first leaf of the post-quantum keys: " +
			"a key that has signed a proof for another BLS key is revealed by a second one, " +
			"never register one post-quantum key for two BLS keys")
	}

	keys := &registrationKeys{}

	if opts.keysLoc != "" {
		if keys.stored, err = keygen.OpenStored(opts.keysLoc, seed, opts.chainID, role); err != nil {
			return fmt.Errorf("bad --%s: %w", keysLocFlag, err)
		}

		defer func() {
			if closeErr := keys.stored.Close(); closeErr != nil && err == nil {
				err = closeErr
			}
		}()
	}

	if keys.leaves, keys.slots, err = opts.ranges(cmd, role, keys.stored); err != nil {
		return err
	}

	if keys.stored == nil && keys.leaves.Full() {
		return fmt.Errorf("a key over all leaves takes more than a day to build: build the keys "+
			"with pq-keys and load them with --%s", keysLocFlag)
	}

	log.WithFields(logrus.Fields{
		"source_min":  opts.accounts.min,
		"source_max":  opts.accounts.max,
		"chain_id":    opts.chainID,
		"role":        role.String(),
		"xmss_leaves": keys.leaves.String(),
		"keys_loc":    opts.keysLoc,
	}).Debug("creating post-quantum registration requests")

	out := newLineWriter(cmd.OutOrStdout(), opts.asJSONList, opts.accounts.count())

	err = orderedRange(cmd.Context(), opts.accounts.min, opts.accounts.max, opts.maxParallel,
		func(ctx context.Context, account uint64) (*pqRegistrationOutput, error) {
			return opts.request(ctx, seed, blsSeed, role, account, keys)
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
	ctx context.Context, seed, blsSeed []byte, role erc8517.Role, account uint64,
	keys *registrationKeys,
) (*pqRegistrationOutput, error) {
	seeds, err := erc8517.Derive(seed, o.chainID, role, account)
	if err != nil {
		return nil, err
	}

	blsKey, err := blskey.DeriveSigning(blsSeed, account)
	if err != nil {
		return nil, err
	}

	key, err := keys.secretKey(seeds.XMSS, account)
	if err != nil {
		return nil, fmt.Errorf("failed to get the leanXMSS key of account %d: %w", account, err)
	}
	defer key.Close()

	var vrfData []byte

	if seeds.VRF != nil {
		if vrfData, err = keys.vrfData(ctx, *seeds.VRF, account); err != nil {
			return nil, fmt.Errorf("failed to get the VRF key of account %d: %w", account, err)
		}
	}

	request, err := registration.New(o.chainID, blsKey.Pubkey, key, vrfData, o.sweepThreshold)
	if err != nil {
		return nil, fmt.Errorf("failed to build the registration of account %d: %w", account, err)
	}

	entry := &pqRegistrationOutput{
		Account:    account,
		Path:       seeds.Path,
		BLSPubkey:  hexPrefix + hex.EncodeToString(request.BLSPubkey[:]),
		XMSSPubkey: hexPrefix + hex.EncodeToString(request.PQData[:xmss.PublicKeySize]),
		PQData:     hexPrefix + hex.EncodeToString(request.PQData),
		LeafIndex:  request.LeafIndex,
		Signature:  hexPrefix + hex.EncodeToString(request.Signature[:]),
		Calldata:   hexPrefix + hex.EncodeToString(request.Calldata()),
	}

	if vrfData != nil {
		sweep := request.SweepThreshold
		entry.VRFData = hexPrefix + hex.EncodeToString(vrfData)
		entry.SweepThreshold = &sweep
	}

	return entry, nil
}

// secretKey returns the leanXMSS key of an account that signs its proof of possession:
// loaded from its tree cache, which leanVM checks against the seed and the public key,
// or built from the seed.
func (k *registrationKeys) secretKey(xmssSeed [32]byte, account uint64) (*xmss.SecretKey, error) {
	if k.stored == nil {
		return xmss.NewSecretKey(xmssSeed, k.leaves)
	}

	pubkey, err := k.stored.PublicKey(account)
	if err != nil {
		return nil, err
	}

	cache, err := k.stored.TreeCache(account)
	if err != nil {
		return nil, err
	}

	return xmss.LoadSecretKey(xmssSeed, pubkey, cache)
}

// vrfData returns the VRF data of a validator: the root of its VRF key, read from the
// files or hashed on the CPU.
func (k *registrationKeys) vrfData(ctx context.Context, vrfSeed [32]byte, account uint64) ([]byte, error) {
	if k.stored != nil {
		root, err := k.stored.VRFRoot(account)
		if err != nil {
			return nil, err
		}

		return root[:], nil
	}

	key, err := vrf.ComputeKey(ctx, vrfSeed, k.slots)
	if err != nil {
		return nil, err
	}

	if key.Root == (vrf.Value{}) {
		return nil, errors.New("the VRF key has a zero root")
	}

	return key.Root[:], nil
}
