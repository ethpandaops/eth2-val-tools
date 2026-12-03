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

# The committed CUDA fatbin is built with this exact toolkit so it is byte-for-byte
# reproducible (CUDA 12.8 is the last line that targets sm_50..sm_120).
CUDA_IMAGE ?= nvidia/cuda:12.8.1-devel-ubuntu22.04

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

## kernels: build the CUDA fatbin with the local nvcc
kernels:
	$(MAKE) -C internal/gpu/kernel

## kernels-docker: build the committed CUDA fatbin reproducibly inside the pinned container
kernels-docker:
	docker run --rm -v "$(CURDIR):/src" -w /src -u "$$(id -u):$$(id -g)" $(CUDA_IMAGE) make -B -C internal/gpu/kernel

## kernels-check: rebuild the CUDA fatbin and verify it matches the committed one
kernels-check:
	$(MAKE) -C internal/gpu/kernel check

## docker: build the image from source
docker:
	docker build -t ghcr.io/ethpandaops/eth2-val-tools:local .

## clean: remove build output
clean:
	rm -rf bin

## help: list targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/^## //'
