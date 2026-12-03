# eth2-val-tools
BUILDTIME := $(shell date -u '+%Y-%m-%dT%H:%M:%SZ')
COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)

GOLDFLAGS += -X 'github.com/ethpandaops/eth2-val-tools/internal/cli.BuildVersion=$(VERSION)'
GOLDFLAGS += -X 'github.com/ethpandaops/eth2-val-tools/internal/cli.BuildTime=$(BUILDTIME)'
GOLDFLAGS += -X 'github.com/ethpandaops/eth2-val-tools/internal/cli.BuildCommit=$(COMMIT)'

# cgo is needed for leanXMSS (pq-keys) and for the Metal backend. CUDA and OpenCL are
# loaded at run time with purego and need neither cgo nor a toolkit.
CGO_ENABLED ?= 1

# The committed CUDA fatbin is built in a container with a pinned toolkit, so it is
# byte-for-byte reproducible: see internal/gpu/kernel/Dockerfile and the Makefile next to it.
KERNEL_DIR := internal/gpu/kernel

.PHONY: all build test lint check kernels kernels-docker kernels-check docker clean help

all: build

## build: build bin/eth2-val-tools
build:
	@echo version: $(VERSION) commit: $(COMMIT)
	env CGO_ENABLED=$(CGO_ENABLED) go build -v -o bin/eth2-val-tools$(shell go env GOEXE) -ldflags="-s -w $(GOLDFLAGS)" .

## test: run unit tests with the race detector
test:
	go test -race ./...

## lint: run golangci-lint on changes since origin/master
lint:
	golangci-lint run --new-from-rev="origin/master" ./...

## check: vet, gofmt, tests and a build without cgo (what CI runs)
check:
	go vet ./...
	@if [ "$$(gofmt -s -l . | wc -l)" -gt 0 ]; then gofmt -s -l .; exit 1; fi
	go test -race -vet=off ./...
	env CGO_ENABLED=0 go build ./...

## kernels: build the CUDA fatbin with the local nvcc (experiments, do not commit)
kernels:
	$(MAKE) -C $(KERNEL_DIR)

## kernels-docker: rebuild the committed CUDA fatbin in the pinned container (needs docker only)
kernels-docker:
	$(MAKE) -C $(KERNEL_DIR) docker

## kernels-check: rebuild the CUDA fatbin in the pinned container and verify the committed one
kernels-check:
	$(MAKE) -C $(KERNEL_DIR) docker-check

## docker: build the image from source
docker:
	docker build -t ghcr.io/ethpandaops/eth2-val-tools:local .

## clean: remove build output
clean:
	rm -rf bin

## help: list targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/^## //'
