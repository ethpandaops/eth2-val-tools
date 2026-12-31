package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/gpu"
	"github.com/ethpandaops/eth2-val-tools/internal/gpu/gputest"
)

const (
	// testMnemonic is the public BIP-39 test vector the golden files were made with.
	testMnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon " +
		"abandon abandon abandon about"

	goldenDir = "testdata/golden"

	// The golden files hold the lowercase address the old tool printed, the new tool
	// prints it with its EIP-55 checksum (decision D2a).
	goldenAddressOld = "0x742d35cc6634c0532925a3b8d73e684b8f8832b2"
	goldenAddressNew = "0x742d35Cc6634C0532925a3b8d73e684b8f8832b2"

	testForkVersion = "0x10000038"
	testGenesisRoot = "0x4b363db94e286120d76eb905340fdd4e54bfe9f06bf33ff6cf5ad27f511bfe95"
)

// runCLI runs the CLI in-process and returns what it printed and its exit code.
func runCLI(ctx context.Context, args ...string) (stdout, stderr string, code int) {
	var outBuf, errBuf bytes.Buffer

	code = Run(ctx, args, &outBuf, &errBuf)

	return outBuf.String(), errBuf.String(), code
}

// cancelledContext returns a context that is already done.
func cancelledContext(t *testing.T) context.Context {
	t.Helper()

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	return ctx
}

// findCommand returns the command of the given name as the root registers it.
func findCommand(t *testing.T, name string) *cobra.Command {
	t.Helper()

	for _, cmd := range newRoot(io.Discard).commands() {
		if cmd.Name() == name {
			return cmd
		}
	}

	require.FailNowf(t, "command not found", "no command %q", name)

	return nil
}

// goldenFile reads a file of the golden directory.
func goldenFile(t *testing.T, name string) string {
	t.Helper()

	data, err := os.ReadFile(filepath.Join(goldenDir, name))
	require.NoError(t, err)

	return string(data)
}

type goldenCase struct {
	Name   string   `json:"name"`
	Args   []string `json:"args"`
	Stdout string   `json:"stdout"`
	Stderr string   `json:"stderr"`
	Exit   int      `json:"exit"`
}

func goldenCases(t *testing.T) []goldenCase {
	t.Helper()

	var cases []goldenCase

	require.NoError(t, json.Unmarshal([]byte(goldenFile(t, "cases.json")), &cases))
	require.NotEmpty(t, cases)

	return cases
}

// expectedStream is the content a golden case expects on a stream: the named file, or
// nothing when no file is named.
func expectedStream(t *testing.T, c goldenCase, file string) string {
	t.Helper()

	if file == "" {
		return ""
	}

	content := goldenFile(t, file)

	if c.Args[0] == "bls-address-change" {
		require.Contains(t, content, goldenAddressOld)
		content = strings.ReplaceAll(content, goldenAddressOld, goldenAddressNew)
	}

	return content
}

// TestGolden replays every case recorded from the old tool. Commands that compute in
// parallel must print the same bytes for any number of workers.
func TestGolden(t *testing.T) {
	for _, c := range goldenCases(t) {
		t.Run(c.Name, func(t *testing.T) {
			t.Parallel()

			require.NotEmpty(t, c.Args)

			wantStdout := expectedStream(t, c, c.Stdout)
			wantStderr := expectedStream(t, c, c.Stderr)

			runs := [][]string{c.Args}

			if c.Exit == 0 && findCommand(t, c.Args[0]).Flags().Lookup("max-parallel") != nil {
				for _, parallel := range []string{"1", "8"} {
					args := append([]string{}, c.Args...)
					runs = append(runs, append(args, "--max-parallel", parallel))
				}
			}

			for _, args := range runs {
				stdout, stderr, code := runCLI(t.Context(), args...)

				assert.Equal(t, c.Exit, code, "exit code of %v", args[len(c.Args):])
				assert.Equal(t, wantStdout, stdout, "stdout of %v", args[len(c.Args):])
				assert.Equal(t, wantStderr, stderr, "stderr of %v", args[len(c.Args):])
			}
		})
	}
}

// TestGoldenCoversParallelCommands makes sure the golden replay runs the commands that
// have --max-parallel, so that TestGolden cannot pass by skipping them.
func TestGoldenCoversParallelCommands(t *testing.T) {
	covered := make(map[string]bool, 4)

	for _, c := range goldenCases(t) {
		if c.Exit == 0 {
			covered[c.Args[0]] = true
		}
	}

	for _, name := range []string{"deposit-data", "pubkeys", "bls-address-change", "pq-seeds"} {
		assert.True(t, covered[name], "no golden success case for %s", name)
	}

	for _, name := range []string{"deposit-data", "pubkeys", "bls-address-change"} {
		assert.NotNil(t, findCommand(t, name).Flags().Lookup("max-parallel"), name)
	}
}

func TestRunBareShowsHelp(t *testing.T) {
	for _, args := range [][]string{nil, {}, {"--help"}, {"help"}} {
		stdout, stderr, code := runCLI(t.Context(), args...)

		assert.Equal(t, 0, code, "args %v", args)
		assert.Empty(t, stderr, "args %v", args)
		assert.Contains(t, stdout, "Usage:\n  eth2-val-tools [flags]\n", "args %v", args)
		assert.Contains(t, stdout, "--log-level string", "args %v", args)

		for _, name := range commandNames(t) {
			assert.Contains(t, stdout, "\n  "+name+" ", "args %v", args)
		}
	}
}

func commandNames(t *testing.T) []string {
	t.Helper()

	commands := newRoot(io.Discard).commands()
	names := make([]string, 0, len(commands))

	for _, cmd := range commands {
		names = append(names, cmd.Name())
	}

	return names
}

func TestCommands(t *testing.T) {
	// The order is the order the old tool registered its commands in, new ones after.
	assert.Equal(t, []string{
		"keystores", "mnemonic", "deposit-data", "pubkeys", "bls-address-change", "pq-seeds",
		"pq-keys", "pq-registration", "devices", "version",
	}, commandNames(t))

	root := newRoot(io.Discard).command()
	assert.Equal(t, "eth2-val-tools", root.Use)
	assert.Equal(t, "Manage Eth2 validator assignments - USE AT YOUR OWN RISK", root.Short)
	assert.True(t, root.SilenceUsage)
	assert.True(t, root.SilenceErrors)

	logLevel := root.PersistentFlags().Lookup("log-level")
	require.NotNil(t, logLevel)
	assert.Equal(t, "info", logLevel.DefValue)
}

func TestRunErrors(t *testing.T) {
	cases := []struct {
		name   string
		args   []string
		stderr string
	}{
		{
			name:   "unknown command",
			args:   []string{"no-such-command"},
			stderr: "unknown command \"no-such-command\" for \"eth2-val-tools\"\n",
		},
		{
			name:   "unknown flag",
			args:   []string{"pubkeys", "--no-such-flag"},
			stderr: "unknown flag: --no-such-flag\n",
		},
		{
			name:   "bad log level",
			args:   []string{"--log-level", "loud", "version"},
			stderr: "invalid log-level: not a valid logrus Level: \"loud\"\n",
		},
		{
			name:   "bad log level without a command",
			args:   []string{"--log-level", "loud"},
			stderr: "invalid log-level: not a valid logrus Level: \"loud\"\n",
		},
		{
			name:   "bad flag value",
			args:   []string{"pubkeys", "--source-min", "-1"},
			stderr: "invalid argument \"-1\" for \"--source-min\" flag: strconv.ParseUint: parsing \"-1\": invalid syntax\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), c.args...)

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t, c.stderr, stderr)
		})
	}
}

// TestCommandsTakeNoArguments checks cobra.NoArgs on every command.
func TestCommandsTakeNoArguments(t *testing.T) {
	for _, name := range commandNames(t) {
		t.Run(name, func(t *testing.T) {
			stdout, stderr, code := runCLI(t.Context(), name, "stray")

			assert.Equal(t, 1, code)
			assert.Empty(t, stdout)
			assert.Equal(t,
				"unknown command \"stray\" for \"eth2-val-tools "+name+"\"\n", stderr)
		})
	}
}

// TestLogLevel checks that commands are silent at the default level, that --log-level
// reaches the logger and that the log goes to stderr without the mnemonic.
func TestLogLevel(t *testing.T) {
	args := []string{"pubkeys", "--validators-mnemonic", testMnemonic, "--source-max", "1"}

	quietStdout, quietStderr, code := runCLI(t.Context(), args...)
	require.Equal(t, 0, code)
	assert.Empty(t, quietStderr)

	for _, level := range []string{"debug", "trace", "DEBUG"} {
		stdout, stderr, code := runCLI(t.Context(), append([]string{"--log-level", level}, args...)...)

		require.Equal(t, 0, code, level)
		assert.Equal(t, quietStdout, stdout, level)
		assert.Contains(t, stderr, "deriving validator public keys", level)
		assert.Contains(t, stderr, "command=pubkeys", level)
		assert.Contains(t, stderr, "package=cli", level)
		assert.NotContains(t, stderr, "abandon", level)
	}

	for _, level := range []string{"info", "warn", "error"} {
		_, stderr, code := runCLI(t.Context(), append(args, "--log-level", level)...)

		require.Equal(t, 0, code, level)
		assert.Empty(t, stderr, level)
	}
}

func TestNewRootLogger(t *testing.T) {
	var stderr bytes.Buffer

	r := newRoot(&stderr)
	r.log.Info("hello")

	formatter, ok := r.log.Formatter.(*logrus.TextFormatter)
	require.True(t, ok)
	assert.True(t, formatter.FullTimestamp)
	assert.Equal(t, "15:04:05", formatter.TimestampFormat)
	assert.Contains(t, stderr.String(), "hello")
}

// TestGPURegistry covers the hook the GPU commands get their registry from.
func TestGPURegistry(t *testing.T) {
	t.Run("without a hook no backend is known", func(t *testing.T) {
		// newRoot sets the hook to the backends of the build: see providers.go.
		r := newRoot(io.Discard)
		require.NotNil(t, r.registry)

		r.registry = nil

		devices, unavailable := r.gpuRegistry().List(t.Context())
		assert.Empty(t, devices)
		assert.Empty(t, unavailable)

		devices, err := r.gpuRegistry().Resolve(t.Context(), "auto")
		require.NoError(t, err)
		assert.Empty(t, devices)
	})

	t.Run("the hook provides the registry", func(t *testing.T) {
		errNoDriver := errors.New("no driver")
		info := gpu.Info{Backend: gpu.BackendCUDA, Index: 0, Name: "reference"}

		r := newRoot(io.Discard)
		r.registry = func(log logrus.FieldLogger) gpu.Registry {
			require.NotNil(t, log)

			return gpu.NewRegistry(log,
				gputest.NewReferenceProvider(gpu.BackendMetal, errNoDriver),
				gputest.NewReferenceProvider(gpu.BackendCUDA, nil,
					gputest.NewReferenceDevice(info)),
			)
		}

		devices, unavailable := r.gpuRegistry().List(t.Context())
		require.Len(t, devices, 1)
		assert.Equal(t, info, devices[0].Info())
		assert.Equal(t, map[gpu.Backend]error{gpu.BackendMetal: errNoDriver}, unavailable)
	})
}

type flagSpec struct {
	def   string
	usage string
}

// localFlags returns the flags a command defines itself.
func localFlags(cmd *cobra.Command) map[string]flagSpec {
	flags := make(map[string]flagSpec, 16)

	cmd.Flags().VisitAll(func(f *pflag.Flag) {
		flags[f.Name] = flagSpec{def: f.DefValue, usage: f.Usage}
	})

	return flags
}

// TestFlagParity compares the flags of the classic commands, their defaults and their
// help texts with the old tool (main.go and pq/seeds.go at b02566f). The only additions
// are the --max-parallel flags of decision D16.
func TestFlagParity(t *testing.T) {
	const (
		minUsage      = "Minimum validator index in HD path range (incl.)"
		maxUsage      = "Maximum validator index in HD path range (excl.)"
		parallelUsage = "Configure maximum number of worker routines doing parallel work."
		listUsage     = "If the json datas should be wrapped with brackets and separated " +
			"with commas, like a json list."
	)

	numCPU := strconv.Itoa(runtime.NumCPU())
	newMaxParallel := flagSpec{def: numCPU, usage: parallelUsage}

	want := map[string]map[string]flagSpec{
		"mnemonic": {},
		"keystores": {
			"pprof": {"false", "Run performance profiling."},
			"max-parallel": {
				strconv.Itoa(min(max(runtime.NumCPU()/2, 1), 10)), parallelUsage,
			},
			"prysm-pass": {"", "Password for all-accounts keystore file (Prysm only)"},
			"out-loc": {
				"assigned_data",
				"Path of the output data for the host, where wallets, keys, secrets dir, " +
					"etc. are written",
			},
			"source-mnemonic": {"", "The validators mnemonic to source account keys from."},
			"source-min":      {"0", minUsage},
			"source-max":      {"0", maxUsage},
			"insecure": {
				"false",
				"Enable to output insecure keystores (faster generation, ONLY for " +
					"ephemeral private testnets",
			},
		},
		"deposit-data": {
			"validators-mnemonic": {"", "Mnemonic to use for validators."},
			"withdrawals-mnemonic": {
				"",
				"Mnemonic to use for BLS withdrawal creds. Only required for 0x00 " +
					"withdrawal credentials.",
			},
			"withdrawal-address": {
				"",
				"Withdrawal address for 0x01, 0x02, and 0xb0 withdrawal credentials. Hex " +
					"encoded with prefix.",
			},
			"withdrawal-credentials-type": {
				"0x00",
				"Type of withdrawal credentials: 0x00 (BLS), 0x01 (execution address), " +
					"0x02 (compounding), or 0xb0 (builder)",
			},
			"source-min":   {"0", minUsage},
			"source-max":   {"0", maxUsage},
			"amount":       {"32000000000", "Amount to deposit, in Gwei"},
			"fork-version": {"", "Fork version, e.g. 0x11223344"},
			"as-json-list": {"false", listUsage},
			"max-parallel": newMaxParallel,
		},
		"pubkeys": {
			"validators-mnemonic": {"", "Mnemonic to use for validators."},
			"source-min":          {"0", minUsage},
			"source-max":          {"0", maxUsage},
			"max-parallel":        newMaxParallel,
		},
		"bls-address-change": {
			"withdrawals-mnemonic": {
				"",
				"Mnemonic to use for BLS withdrawal creds. Withdrawal accounts are " +
					"assumed to have standard paths relative to validators.",
			},
			"source-min": {"0", minUsage},
			"source-max": {"0", maxUsage},
			"genesis-validators-root": {
				"", "Genesis validators root. Hex encoded with prefix.",
			},
			"execution-address": {
				"", "Execution address to withdraw to. Hex encoded with prefix.",
			},
			"fork-version": {"", "Genesis fork version, e.g. 0x11223344"},
			"as-json-list": {"false", listUsage},
			"max-parallel": newMaxParallel,
		},
		"pq-seeds": {
			"generation": {"0", generationUsage},
			"mnemonic":   {"", "Mnemonic to derive the post-quantum seeds from."},
			"passphrase": {"", "Optional BIP-39 passphrase of the mnemonic."},
			"chain-id": {
				"0",
				"EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, " +
					"e.g. 1 for mainnet.",
			},
			"role": {
				"validator",
				"Role of the accounts: validator or builder. Builders have no VRF seed.",
			},
			"source-min":   {"0", "Minimum account index in HD path range (incl.)"},
			"source-max":   {"0", "Maximum account index in HD path range (excl.)"},
			"as-json-list": {"false", listUsage},
		},
	}

	short := map[string]string{
		"mnemonic":  "Create a random mnemonic",
		"keystores": "Build range of keystores for any target format",
		"deposit-data": "Create deposit data for the given range of validators with " +
			"configurable withdrawal credentials. 1 json-encoded deposit data per line.",
		"pubkeys": "List pubkeys of the given range of validators. Output encoded as one " +
			"pubkey per line.",
		"bls-address-change": "Create signed BLS to execution address change messages for " +
			"the given range of validators. 1 json-encoded message per line.",
		"pq-seeds": "Derive ERC-8517 post-quantum seeds (account seed, leanXMSS seed, VRF " +
			"seed) for the given range of accounts. 1 json-encoded entry per line.",
	}

	for name, flags := range want {
		t.Run(name, func(t *testing.T) {
			cmd := findCommand(t, name)

			assert.Equal(t, flags, localFlags(cmd))
			assert.Equal(t, short[name], cmd.Short)
			assert.Equal(t, name, cmd.Use)
		})
	}
}
