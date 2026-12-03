// Command eth2-val-tools manages Eth2 validator keys, deposits and post-quantum seeds.
package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"

	"github.com/ethpandaops/eth2-val-tools/internal/cli"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	code := cli.Run(ctx, os.Args[1:], os.Stdout, os.Stderr)

	stop()
	os.Exit(code)
}
