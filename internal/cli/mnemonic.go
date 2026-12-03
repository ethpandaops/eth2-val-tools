package cli

import (
	"fmt"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/mnemonic"
)

// newMnemonicCmd creates the mnemonic command, which prints a new random mnemonic.
func newMnemonicCmd(log logrus.FieldLogger) *cobra.Command {
	log = log.WithField("command", "mnemonic")

	return &cobra.Command{
		Use:   "mnemonic",
		Short: "Create a random mnemonic",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			log.WithField("entropy_bits", mnemonic.EntropyBits).Debug("generating a mnemonic")

			words, err := mnemonic.Generate()
			if err != nil {
				return err
			}

			// No trailing newline, as the old tool printed it: scripts capture the
			// output as it is.
			if _, err := fmt.Fprint(cmd.OutOrStdout(), words); err != nil {
				return fmt.Errorf("failed to write output: %w", err)
			}

			return nil
		},
	}
}
