package cli

import (
	"fmt"
	"strconv"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/ethpandaops/eth2-val-tools/internal/pq"
)

// Each tree accepts either an inclusive range or its ERC-8519 log lifetime.
type treeRangeFlags struct {
	interval, lifetime, indices string
}

var (
	xmssRange = treeRangeFlags{xmssLeavesFlag, "xmss-log-lifetime", "leaves"}
	vrfRange  = treeRangeFlags{vrfSlotsFlag, "vrf-log-lifetime", "slots"}
)

func (f treeRangeFlags) register(cmd *cobra.Command, usage string) {
	cmd.Flags().String(f.interval, "", usage)
	cmd.Flags().String(f.lifetime, "", fmt.Sprintf(
		"ERC-8519 log lifetime `b` (0 through 32). Use the first 2^b %s. Alternative to --%s.", f.indices, f.interval))
	cmd.MarkFlagsMutuallyExclusive(f.interval, f.lifetime)
}

func (f treeRangeFlags) specified(flags *pflag.FlagSet) bool {
	return flags.Changed(f.interval) || flags.Changed(f.lifetime)
}

// An explicitly shorter lifetime selects development-network pruning. Ranges
// read from disk or supplied as explicit intervals never select it on their own.
func devnetPruningEnabled(flags *pflag.FlagSet, configured bool, leaves, slots pq.Range, withVRF bool) bool {
	if flags.Changed("devnet-pruning") {
		return configured
	}
	return (flags.Changed(xmssRange.lifetime) && !leaves.Full()) ||
		(withVRF && flags.Changed(vrfRange.lifetime) && !slots.Full())
}

// resolve returns the explicitly requested range, or the saved range when neither
// flag is set. An explicit range must agree with a saved one.
func (f treeRangeFlags) resolve(flags *pflag.FlagSet, stored *pq.Range) (pq.Range, error) {
	flag := flags.Lookup(f.interval)
	if flags.Changed(f.lifetime) {
		flag = flags.Lookup(f.lifetime)
	}
	if !flag.Changed {
		if stored != nil {
			return *stored, nil
		}
		return pq.Range{}, fmt.Errorf("set --%s or --%s", f.interval, f.lifetime)
	}

	var given pq.Range
	var err error
	if flag.Name == f.lifetime {
		b, parseErr := strconv.ParseUint(flag.Value.String(), 10, 8)
		if parseErr != nil {
			return pq.Range{}, fmt.Errorf("bad --%s: expected an integer from 0 through 32", flag.Name)
		}
		given, err = pq.RangeFromLogLifetime(uint8(b))
	} else {
		given, err = pq.ParseRange(flag.Value.String())
		if err == nil && f == xmssRange {
			_, err = given.XMSSLogLifetime()
		}
	}
	if err != nil {
		return pq.Range{}, fmt.Errorf("bad --%s: %w", flag.Name, err)
	}
	if stored != nil && given != *stored {
		return pq.Range{}, fmt.Errorf("--%s selects %s, the keys of --%s are over the %s %s",
			flag.Name, given, keysLocFlag, f.indices, *stored)
	}
	return given, nil
}
