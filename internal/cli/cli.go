// Package cli is the command line of eth2-val-tools: it parses flags, calls one function
// of a domain package per command and prints the result.
package cli

import (
	"context"
	"fmt"
	"io"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
)

// Build information, set at link time with -ldflags "-X ...".
var (
	// BuildVersion is the released version or the git description of the build.
	BuildVersion = "dev"
	// BuildTime is the UTC time of the build.
	BuildTime = ""
	// BuildCommit is the git commit of the build.
	BuildCommit = ""
)

// Process exit codes.
const (
	exitOK    = 0
	exitError = 1
)

const (
	logLevelFlag    = "log-level"
	defaultLogLevel = "info"
)

// root is the state the commands of one invocation share.
type root struct {
	// log is the logger of the invocation. It writes to stderr.
	log *logrus.Logger
	// stderr receives the log and the error a failed command returns.
	stderr io.Writer
	// registry creates the GPU registry for the commands that hash on GPUs: newRegistry,
	// which tests replace to inject devices. With nil no backend is known: see
	// gpuRegistry.
	registry func(log logrus.FieldLogger) gpu.Registry
}

// newRoot creates the state of one invocation that logs to stderr.
func newRoot(stderr io.Writer) *root {
	log := logrus.New()
	log.SetOutput(stderr)
	log.SetFormatter(&logrus.TextFormatter{
		FullTimestamp:   true,
		TimestampFormat: "15:04:05",
	})

	return &root{
		log:      log,
		stderr:   stderr,
		registry: newRegistry,
	}
}

// Run executes the CLI and returns the process exit code: 0, or 1 on any error.
// The error is printed to stderr on a single line. The commands stop when ctx is done.
func Run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	return newRoot(stderr).run(ctx, args, stdout)
}

// run executes the root command with args and returns the process exit code.
func (r *root) run(ctx context.Context, args []string, stdout io.Writer) int {
	cmd := r.command()
	// A nil slice makes cobra read os.Args.
	cmd.SetArgs(append([]string{}, args...))
	cmd.SetOut(stdout)
	cmd.SetErr(r.stderr)

	if err := cmd.ExecuteContext(ctx); err != nil {
		// Nothing is left to report a failed write to.
		_, _ = fmt.Fprintln(r.stderr, err)

		return exitError
	}

	return exitOK
}

// command builds the root command with every command of commands below it.
func (r *root) command() *cobra.Command {
	var logLevel string

	cmd := &cobra.Command{
		Use:   "eth2-val-tools",
		Short: "Manage Eth2 validator assignments - USE AT YOUR OWN RISK",
		Long: "Manage Eth2 validator assignments for automated deployments, " +
			"originally built by @protolambda.",
		SilenceUsage:  true,
		SilenceErrors: true,
		PersistentPreRunE: func(*cobra.Command, []string) error {
			level, err := logrus.ParseLevel(logLevel)
			if err != nil {
				return fmt.Errorf("invalid %s: %w", logLevelFlag, err)
			}

			r.log.SetLevel(level)

			return nil
		},
		RunE: func(cmd *cobra.Command, _ []string) error {
			return cmd.Help()
		},
	}

	cmd.PersistentFlags().StringVar(&logLevel, logLevelFlag, defaultLogLevel,
		"Log level: panic, fatal, error, warn, info, debug or trace.")

	cmd.AddCommand(r.commands()...)

	return cmd
}

// commands returns every command of the tool, in the order the old tool registered
// them. New commands are added to this list.
func (r *root) commands() []*cobra.Command {
	log := r.log.WithField("package", "cli")

	return []*cobra.Command{
		newKeystoresCmd(log),
		newMnemonicCmd(log),
		newDepositDataCmd(log),
		newPubkeysCmd(log),
		newBLSAddressChangeCmd(log),
		newPQSeedsCmd(log),
		newPQKeysCmd(log, r.gpuRegistry),
		newPQRegistrationCmd(log),
		newDevicesCmd(log, r.gpuRegistry),
		newVersionCmd(log),
	}
}

// gpuRegistry returns the GPU registry of this invocation: the one the registry hook
// creates, or a registry without backends, which lists and resolves no device, when
// the hook is not set.
func (r *root) gpuRegistry() gpu.Registry {
	if r.registry == nil {
		return gpu.NewRegistry(r.log)
	}

	return r.registry(r.log)
}
