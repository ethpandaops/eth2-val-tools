package cli

import (
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/ethpandaops/eth2-val-tools/internal/pq/xmss"
)

// setBuildInfo sets the link-time variables for the duration of a test.
func setBuildInfo(t *testing.T, version, commit, buildTime string) {
	t.Helper()

	oldVersion, oldCommit, oldTime := BuildVersion, BuildCommit, BuildTime

	t.Cleanup(func() {
		BuildVersion, BuildCommit, BuildTime = oldVersion, oldCommit, oldTime
	})

	BuildVersion, BuildCommit, BuildTime = version, commit, buildTime
}

func TestVersionCommand(t *testing.T) {
	leanXMSS := "no (built without cgo)"
	if xmss.Supported {
		leanXMSS = "yes"
	}

	rest := "go: " + runtime.Version() + " " + runtime.GOOS + "/" + runtime.GOARCH + "\n" +
		"leanXMSS: " + leanXMSS + "\n"

	cases := []struct {
		name      string
		version   string
		commit    string
		buildTime string
		firstLine string
	}{
		{
			name:    "release build",
			version: "v1.2.3", commit: "b02566f", buildTime: "2026-01-02T03:04:05Z",
			firstLine: "eth2-val-tools v1.2.3 (b02566f, 2026-01-02T03:04:05Z)\n",
		},
		{
			name:      "plain go build",
			version:   "dev",
			firstLine: "eth2-val-tools dev (unknown, unknown)\n",
		},
		{
			name:      "nothing set",
			firstLine: "eth2-val-tools unknown (unknown, unknown)\n",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			setBuildInfo(t, c.version, c.commit, c.buildTime)

			stdout, stderr, code := runCLI(t.Context(), "version")
			require.Equal(t, 0, code)
			assert.Equal(t, c.firstLine+rest, stdout)
			assert.Empty(t, stderr)
		})
	}
}

func TestVersionDefaults(t *testing.T) {
	// What a build without -ldflags reports.
	assert.Equal(t, "dev", BuildVersion)
	assert.Empty(t, BuildCommit)
	assert.Empty(t, BuildTime)

	assert.Empty(t, localFlags(findCommand(t, "version")))
}
