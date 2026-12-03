package cli

import (
	"fmt"
	"runtime"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// unknownBuildInfo stands in for build information that was not set at link time.
const unknownBuildInfo = "unknown"

// newVersionCmd creates the version command, which prints what this binary was built
// from and whether it can derive leanXMSS keys.
func newVersionCmd(_ logrus.FieldLogger) *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print the version of this build and what it supports",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if _, err := fmt.Fprint(cmd.OutOrStdout(), versionText()); err != nil {
				return fmt.Errorf("failed to write output: %w", err)
			}

			return nil
		},
	}
}

// versionText is the output of the version command.
func versionText() string {
	leanXMSS := "no (built without cgo)"
	if xmss.Supported {
		leanXMSS = "yes"
	}

	return fmt.Sprintf("eth2-val-tools %s (%s, %s)\ngo: %s %s/%s\nleanXMSS: %s\n",
		buildInfo(BuildVersion), buildInfo(BuildCommit), buildInfo(BuildTime),
		runtime.Version(), runtime.GOOS, runtime.GOARCH,
		leanXMSS)
}

// buildInfo returns a link-time value, or "unknown" if it was not set.
func buildInfo(value string) string {
	if value == "" {
		return unknownBuildInfo
	}

	return value
}
