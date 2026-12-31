package cli

import (
	"encoding/hex"
	"fmt"
	"runtime"
	"strings"

	"github.com/ethpandaops/go-eth2-client/spec/bellatrix"
	"github.com/ethpandaops/go-eth2-client/spec/phase0"
	"github.com/spf13/pflag"
	"golang.org/x/text/unicode/norm"

	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
)

// What the indexes of an account range are called in the help of a command.
const (
	nounValidatorIndex = "validator index"
	nounAccountIndex   = "account index"
)

// Help texts that several commands share, as the old tool printed them.
const (
	maxParallelUsage = "Configure maximum number of worker routines doing parallel work."
	asJSONListUsage  = "If the json datas should be wrapped with brackets and separated " +
		"with commas, like a json list."
)

const devnetPruningUsage = "Enable ERC-8519 pruned keystores on a development network. Each tree must cover 0 through 2^b-1. " +
	"An explicit log lifetime below 32 enables pruning unless --devnet-pruning=false."

const generationUsage = "ERC-8517 key generation (0 through 2147483647). Use the original generation to restore keys."

const hexPrefix = "0x"

// accountRange is the half-open range of account indexes [min, max) of the
// --source-min and --source-max flags.
type accountRange struct {
	min uint64
	max uint64
}

// register adds --source-min and --source-max to fs. noun names what is counted.
func (r *accountRange) register(fs *pflag.FlagSet, noun string) {
	fs.Uint64Var(&r.min, "source-min", 0,
		fmt.Sprintf("Minimum %s in HD path range (incl.)", noun))
	fs.Uint64Var(&r.max, "source-max", 0,
		fmt.Sprintf("Maximum %s in HD path range (excl.)", noun))
}

// validate rejects a range that ends before it starts.
func (r *accountRange) validate() error {
	if r.max < r.min {
		return fmt.Errorf("invalid range: source-max %d is below source-min %d", r.max, r.min)
	}

	return nil
}

// count is the number of accounts in a valid range.
func (r *accountRange) count() uint64 {
	return r.max - r.min
}

// registerMaxParallel adds --max-parallel with the number of CPUs as default to fs.
func registerMaxParallel(fs *pflag.FlagSet, maxParallel *int) {
	fs.IntVar(maxParallel, "max-parallel", runtime.NumCPU(), maxParallelUsage)
}

// validateMaxParallel rejects a --max-parallel value that allows no worker.
func validateMaxParallel(maxParallel int) error {
	if maxParallel <= 0 {
		return fmt.Errorf("invalid max-parallel %d", maxParallel)
	}

	return nil
}

func pqMnemonicSeed(words, passphrase string) ([]byte, error) {
	return mnemonicSeed("bad mnemonic", norm.NFKD.String(words), norm.NFKD.String(passphrase))
}

// mnemonicSeed returns the BIP-39 seed of a mnemonic flag. what describes the flag in
// the error, for example "bad validator mnemonic".
func mnemonicSeed(what, words, passphrase string) ([]byte, error) {
	seed, err := mnemonic.Seed(words, passphrase)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", what, err)
	}

	return seed, nil
}

// parseHex decodes exactly size bytes of hex, with or without the 0x prefix.
func parseHex(s string, size int) ([]byte, error) {
	data, err := hex.DecodeString(strings.TrimPrefix(s, hexPrefix))
	if err != nil || len(data) != size {
		return nil, fmt.Errorf("expected %d bytes of hex, got %q", size, s)
	}

	return data, nil
}

// parseForkVersion decodes a fork version, for example 0x10000038.
func parseForkVersion(s string) (phase0.Version, error) {
	var version phase0.Version

	data, err := parseHex(s, len(version))
	if err != nil {
		return version, err
	}

	copy(version[:], data)

	return version, nil
}

// parseRoot decodes a 32-byte root.
func parseRoot(s string) (phase0.Root, error) {
	var root phase0.Root

	data, err := parseHex(s, len(root))
	if err != nil {
		return root, err
	}

	copy(root[:], data)

	return root, nil
}

// parseAddress decodes an execution address. Its case is not checked against EIP-55.
func parseAddress(s string) (bellatrix.ExecutionAddress, error) {
	var address bellatrix.ExecutionAddress

	data, err := parseHex(s, len(address))
	if err != nil {
		return address, err
	}

	copy(address[:], data)

	return address, nil
}
