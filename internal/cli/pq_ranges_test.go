package cli

import (
	"encoding/json"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/erc8519"
)

func TestPQLogLifetimeCommands(t *testing.T) {
	requireLeanXMSS(t)
	out := t.TempDir()
	common := []string{"--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID), "--source-max", "1"}
	run := func(command string, options ...string) (string, string, int) {
		args := append([]string{command}, common...)
		return runCLI(t.Context(), append(args, options...)...)
	}

	_, stderr, code := run("pq-keys", "--xmss-log-lifetime=2", "--vrf-log-lifetime=0", "--gpu=off", "--out-loc", out)
	require.Equal(t, 0, code, stderr)
	want, stderr, code := run("pq-registration", "--xmss-leaves=0:3", "--vrf-slots=0:0")
	require.Equal(t, 0, code, stderr)

	// Stored and freshly derived keys must produce the same signed registration.
	for _, args := range [][]string{
		{"--xmss-log-lifetime=2", "--vrf-log-lifetime=0"},
		{"--xmss-log-lifetime=2", "--vrf-slots=0:0", "--keys-loc", out},
		{"--xmss-leaves=0:3", "--vrf-log-lifetime=0", "--keys-loc", out},
	} {
		got, stderr, code := run("pq-registration", args...)
		require.Equal(t, 0, code, stderr)
		require.Equal(t, want, got)
	}

	reg := parseRegistrations(t, want)[0]
	data := requireFile(t, filepath.Join(out, "keys", reg.XMSSPubkey, "voting-keystore.json"))
	var ks erc8519.Keystore
	require.NoError(t, json.Unmarshal(data, &ks))
	require.NotNil(t, ks.XMSSLogLifetime)
	require.NotNil(t, ks.VRFLogLifetime)
	assert.EqualValues(t, 2, *ks.XMSSLogLifetime)
	assert.Zero(t, *ks.VRFLogLifetime)

	for _, tc := range []struct{ option, message string }{
		{"--xmss-log-lifetime=1", "over the leaves 0:3"},
		{"--vrf-log-lifetime=1", "over the slots 0:0"},
	} {
		stdout, stderr, code := run("pq-registration", tc.option, "--keys-loc", out)
		require.NotZero(t, code)
		assert.Empty(t, stdout)
		assert.Contains(t, stderr, tc.message)
	}

	// Neither saved ranges nor explicit interval flags enable pruning. An explicit
	// opt-out takes precedence even when the caller supplies both short lifetimes.
	for _, options := range [][]string{
		{"--keys-loc", out},
		{"--keys-loc", out, "--xmss-leaves=0:3", "--vrf-slots=0:0"},
		{"--keys-loc", out, "--xmss-log-lifetime=2", "--vrf-log-lifetime=0", "--devnet-pruning=false"},
	} {
		stdout, stderr, code := run("pq-registration", options...)
		require.NotZero(t, code)
		assert.Empty(t, stdout)
		assert.Contains(t, stderr, "devnet pruning is disabled")
		assert.Contains(t, stderr, "matching log lifetime below 32")
	}

	// A short lifetime also enables range validation for the other active tree.
	for _, tc := range []struct{ command, message string }{
		{"pq-keys", "zero-based power-of-two ranges with devnet pruning enabled"},
		{"pq-registration", "--vrf-slots must cover 0 through 2^b-1 when devnet pruning is enabled"},
	} {
		stdout, stderr, code := run(tc.command, "--xmss-log-lifetime=2", "--vrf-slots=1:7")
		require.NotZero(t, code)
		assert.Empty(t, stdout)
		assert.Contains(t, stderr, tc.message)
	}

	// A builder needs only its XMSS lifetime.
	builder, stderr, code := run("pq-registration", "--role=builder", "--xmss-log-lifetime=0")
	require.Equal(t, 0, code, stderr)
	assert.Empty(t, parseRegistrations(t, builder)[0].VRFData)
}

func TestPQKeysImplicitPruning(t *testing.T) {
	requireLeanXMSS(t)
	for _, tc := range []struct {
		name         string
		flags        []string
		wantKeystore bool
	}{
		{"validator XMSS lifetime", []string{"--xmss-log-lifetime=0", "--vrf-slots=0:7"}, true},
		{"validator VRF lifetime", []string{"--xmss-leaves=0:3", "--vrf-log-lifetime=0"}, true},
		{"builder XMSS lifetime", []string{"--role=builder", "--xmss-log-lifetime=0"}, true},
		{"intervals only", []string{"--xmss-leaves=0:3", "--vrf-slots=0:7"}, false},
		{"explicit opt-out", []string{"--xmss-log-lifetime=0", "--vrf-log-lifetime=3", "--devnet-pruning=false"}, false},
		{"builder ignores VRF lifetime", []string{"--role=builder", "--xmss-leaves=0:3", "--vrf-log-lifetime=0"}, false},
		{"disabled VRF ignores lifetime", []string{"--vrf=false", "--xmss-leaves=0:3", "--vrf-log-lifetime=0"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := t.TempDir()
			args := []string{"pq-keys", "--mnemonic", testMnemonic, "--chain-id", strconv.Itoa(testChainID), "--source-max=1", "--gpu=off", "--out-loc", out}
			_, stderr, code := runCLI(t.Context(), append(args, tc.flags...)...)
			require.Equal(t, 0, code, stderr)
			files, err := filepath.Glob(filepath.Join(out, "keys", "*", "voting-keystore.json"))
			require.NoError(t, err)
			if tc.wantKeystore {
				require.Len(t, files, 1)
			} else {
				require.Empty(t, files)
			}
		})
	}
}

func TestPQRegistrationFullLifetimeDoesNotEnablePruning(t *testing.T) {
	requireLeanXMSS(t)
	// With no accounts requested the CLI can validate a short native XMSS range
	// alongside a full VRF tree without hashing any slots.
	common := []string{"pq-registration", "--mnemonic", testMnemonic, "--chain-id", "1", "--source-max=0"}
	_, stderr, code := runCLI(t.Context(), append(common, "--xmss-leaves=0:3", "--vrf-log-lifetime=32")...)
	require.Equal(t, 0, code, stderr)
	_, stderr, code = runCLI(t.Context(), append(common, "--xmss-log-lifetime=32", "--vrf-slots=1:2")...)
	require.NotZero(t, code)
	assert.Contains(t, stderr, "load them with --keys-loc")
}

func TestPQLogLifetimeErrors(t *testing.T) {
	requireLeanXMSS(t)
	for _, command := range []string{"pq-keys", "pq-registration"} {
		for _, tc := range []struct {
			name    string
			flags   []string
			message string
		}{
			{"two XMSS forms", []string{"--xmss-leaves=0:3", "--xmss-log-lifetime=2"}, "none of the others can be"},
			{"two VRF forms", []string{"--xmss-log-lifetime=0", "--vrf-slots=0:7", "--vrf-log-lifetime=2"}, "none of the others can be"},
			{"nonzero XMSS start", []string{"--xmss-leaves=1:2"}, "must cover 0 through 2^b-1"},
			{"non-power-of-two XMSS", []string{"--xmss-leaves=0:4"}, "must cover 0 through 2^b-1"},
			{"negative XMSS", []string{"--xmss-log-lifetime=-1"}, "bad --xmss-log-lifetime"},
			{"VRF above 32", []string{"--xmss-log-lifetime=0", "--vrf-log-lifetime=33"}, "bad --vrf-log-lifetime"},
			{"fractional XMSS", []string{"--xmss-log-lifetime=2.5"}, "bad --xmss-log-lifetime"},
			{"empty VRF", []string{"--xmss-leaves=0:0", "--vrf-log-lifetime="}, "bad --vrf-log-lifetime"},
		} {
			t.Run(command+"/"+tc.name, func(t *testing.T) {
				args := []string{command, "--mnemonic", testMnemonic, "--chain-id", "1"}
				stdout, stderr, code := runCLI(t.Context(), append(args, tc.flags...)...)
				require.NotZero(t, code)
				assert.Empty(t, stdout)
				assert.Contains(t, stderr, tc.message)
			})
		}
	}
}
