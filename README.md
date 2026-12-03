# eth2-val-tools

__*Warning: Use at your own RISK, this is all very EXPERIMENTAL*__

Validator key tooling for automated testnet deployments: BLS keystores for every consensus client, deposit data, BLS-to-execution changes, and the post-quantum keys of [ERC-8517](https://github.com/ethereum/ERCs/blob/master/ERCS/erc-8517.md) accounts, with the VRF trees hashed on GPUs.

This is a rewrite of [protolambda/eth2-val-tools](https://github.com/protolambda/eth2-val-tools) with the same commands, flags and outputs. See [Coming from protolambda/eth2-val-tools](#coming-from-protolambdaeth2-val-tools) for the differences.

- [Install](#install)
- [Commands](#commands): [`keystores`](#keystores), [`mnemonic`](#mnemonic), [`deposit-data`](#deposit-data), [`bls-address-change`](#bls-address-change), [`pubkeys`](#pubkeys), [`pq-seeds`](#pq-seeds), [`pq-keys`](#pq-keys), [`devices`](#devices), [`version`](#version)
- [GPU](#gpu)
- [Keystore output](#keystore-output)
- [Development](#development)
- [Coming from protolambda/eth2-val-tools](#coming-from-protolambdaeth2-val-tools)
- [License](#license)

## Install

### From source

```shell
go install github.com/ethpandaops/eth2-val-tools@latest
```

This needs Go 1.26 or newer. `pq-keys` also needs a C compiler, because the leanXMSS keys come from the [leanVM Go bindings](https://github.com/leanEthereum/leanVM/tree/main/bindings/go), which use cgo. A build without cgo (`CGO_ENABLED=0`) works for every command except `pq-keys`, and has no Metal backend. `eth2-val-tools version` shows what a binary supports.

### Release binaries

The [GitHub releases](https://github.com/ethpandaops/eth2-val-tools/releases) have binaries for linux/amd64, linux/arm64, darwin/arm64 and windows/amd64, all built with cgo. The `snapshot` release is the latest build of `master`.

### Docker

```shell
docker run --rm ghcr.io/ethpandaops/eth2-val-tools:latest mnemonic
```

The image is `ghcr.io/ethpandaops/eth2-val-tools`, the binary is at `/app/eth2-val-tools` and is the entrypoint.

| Tag | Content |
| --- | --- |
| `latest`, `v<version>` | the latest release, a specific release |
| `master`, `master-latest` | the latest build of `master` |

To use an NVIDIA GPU in a container, see [Docker](#docker-1) in the GPU section.

## Commands

```
Manage Eth2 validator assignments for automated deployments, originally built by @protolambda.

Usage:
  eth2-val-tools [flags]
  eth2-val-tools [command]

Available Commands:
  bls-address-change Create signed BLS to execution address change messages for the given range of validators. 1 json-encoded message per line.
  completion         Generate the autocompletion script for the specified shell
  deposit-data       Create deposit data for the given range of validators with configurable withdrawal credentials. 1 json-encoded deposit data per line.
  devices            List the GPUs pq-keys can hash VRF trees on, by the names its --gpu flag takes, and the GPU backends that cannot be used.
  help               Help about any command
  keystores          Build range of keystores for any target format
  mnemonic           Create a random mnemonic
  pq-keys            Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, leanXMSS public keys, VRF roots and VRF tree states. SLOW: every validator's VRF tree takes minutes.
  pq-seeds           Derive ERC-8517 post-quantum seeds (account seed, leanXMSS seed, VRF seed) for the given range of accounts. 1 json-encoded entry per line.
  pubkeys            List pubkeys of the given range of validators. Output encoded as one pubkey per line.
  version            Print the version of this build and what it supports

Flags:
  -h, --help               help for eth2-val-tools
      --log-level string   Log level: panic, fatal, error, warn, info, debug or trace. (default "info")

Use "eth2-val-tools [command] --help" for more information about a command.
```

Notes that apply to all commands:

- Results go to stdout, logs and warnings to stderr. `--log-level` is a global flag and is left out of the help texts below.
- Account ranges are `[--source-min, --source-max)`. A `--source-max` below `--source-min` is an error.
- The help texts below are pasted from a build on a 32-thread machine. The default of `--max-parallel` is not fixed: it is the number of CPUs of the machine the tool runs on, and for `keystores` half of that, at most 10.
- `deposit-data`, `pubkeys` and `bls-address-change` compute accounts in parallel but print them in account order, as they become ready.

### `keystores`

Builds keystores and secrets in the layout of every supported client, for a mnemonic and an account range. The layouts are described in [Keystore output](#keystore-output).

```
Build range of keystores for any target format

Usage:
  eth2-val-tools keystores [flags]

Flags:
  -h, --help                     help for keystores
      --insecure                 Enable to output insecure keystores (faster generation, ONLY for ephemeral private testnets
      --max-parallel int         Configure maximum number of worker routines doing parallel work. (default 10)
      --out-loc string           Path of the output data for the host, where wallets, keys, secrets dir, etc. are written (default "assigned_data")
      --pprof                    Run performance profiling.
      --prysm-pass string        Password for all-accounts keystore file (Prysm only)
      --source-max uint          Maximum validator index in HD path range (excl.)
      --source-min uint          Minimum validator index in HD path range (incl.)
      --source-mnemonic string   The validators mnemonic to source account keys from.
```

`--out-loc` must not exist or must be empty: keystores are never mixed into an earlier run. Every keystore gets its own random passphrase. `--insecure` lowers the PBKDF2 iteration count of the keystores to 2, which makes them fast to write and to load, and worthless as protection. `--pprof` writes `cpu.pprof` to the current directory.

Example, keystores of the first 64 validators of a mnemonic for a private testnet:
```shell
eth2-val-tools keystores --insecure --source-mnemonic="$(eth2-val-tools mnemonic)" \
  --source-min=0 --source-max=64 --prysm-pass=prysm --out-loc=assigned_data
```

### `mnemonic`

Outputs a bare BIP-39 mnemonic of 256 bits of entropy, or stops with exit code 1.

```
Create a random mnemonic

Usage:
  eth2-val-tools mnemonic [flags]

Flags:
  -h, --help   help for mnemonic
```

### `deposit-data`

Generates the deposit data of a range of accounts. Supports the withdrawal credential types 0x00, 0x01, 0x02 and 0xb0.

```
Create deposit data for the given range of validators with configurable withdrawal credentials. 1 json-encoded deposit data per line.

Usage:
  eth2-val-tools deposit-data [flags]

Flags:
      --amount uint                          Amount to deposit, in Gwei (default 32000000000)
      --as-json-list                         If the json datas should be wrapped with brackets and separated with commas, like a json list.
      --fork-version string                  Fork version, e.g. 0x11223344
  -h, --help                                 help for deposit-data
      --max-parallel int                     Configure maximum number of worker routines doing parallel work. (default 32)
      --source-max uint                      Maximum validator index in HD path range (excl.)
      --source-min uint                      Minimum validator index in HD path range (incl.)
      --validators-mnemonic string           Mnemonic to use for validators.
      --withdrawal-address string            Withdrawal address for 0x01, 0x02, and 0xb0 withdrawal credentials. Hex encoded with prefix.
      --withdrawal-credentials-type string   Type of withdrawal credentials: 0x00 (BLS), 0x01 (execution address), 0x02 (compounding), or 0xb0 (builder) (default "0x00")
      --withdrawals-mnemonic string          Mnemonic to use for BLS withdrawal creds. Only required for 0x00 withdrawal credentials.
```

#### Withdrawal credential types

| Type | Name | Requires | Use |
| --- | --- | --- | --- |
| `0x00` | BLS | `--withdrawals-mnemonic` | Traditional BLS withdrawal credentials (default) |
| `0x01` | Execution address | `--withdrawal-address` | Withdrawals to an execution address |
| `0x02` | Compounding | `--withdrawal-address` | Compounding validators (EIP-7251) |
| `0xb0` | Builder | `--withdrawal-address` | Builders of ePBS (EIP-7732) |

#### Examples

Traditional BLS withdrawal credentials:
```shell
eth2-val-tools deposit-data \
  --validators-mnemonic="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about" \
  --withdrawals-mnemonic="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about" \
  --source-min=0 --source-max=5 \
  --fork-version=0x00000000 \
  --withdrawal-credentials-type=0x00
```

Execution address withdrawal credentials:
```shell
eth2-val-tools deposit-data \
  --validators-mnemonic="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about" \
  --withdrawal-address=0x742d35Cc6634C0532925a3b8D73e684B8F8832B2 \
  --source-min=0 --source-max=5 \
  --fork-version=0x00000000 \
  --withdrawal-credentials-type=0x01
```

Compounding withdrawal credentials:
```shell
eth2-val-tools deposit-data \
  --validators-mnemonic="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about" \
  --withdrawal-address=0x742d35Cc6634C0532925a3b8D73e684B8F8832B2 \
  --source-min=0 --source-max=5 \
  --fork-version=0x00000000 \
  --withdrawal-credentials-type=0x02
```

Builder withdrawal credentials (ePBS):
```shell
eth2-val-tools deposit-data \
  --validators-mnemonic="abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about" \
  --withdrawal-address=0x742d35Cc6634C0532925a3b8D73e684B8F8832B2 \
  --source-min=0 --source-max=5 \
  --fork-version=0x00000000 \
  --withdrawal-credentials-type=0xb0
```

### `bls-address-change`

```
Create signed BLS to execution address change messages for the given range of validators. 1 json-encoded message per line.

Usage:
  eth2-val-tools bls-address-change [flags]

Flags:
      --as-json-list                     If the json datas should be wrapped with brackets and separated with commas, like a json list.
      --execution-address string         Execution address to withdraw to. Hex encoded with prefix.
      --fork-version string              Genesis fork version, e.g. 0x11223344
      --genesis-validators-root string   Genesis validators root. Hex encoded with prefix.
  -h, --help                             help for bls-address-change
      --max-parallel int                 Configure maximum number of worker routines doing parallel work. (default 32)
      --source-max uint                  Maximum validator index in HD path range (excl.)
      --source-min uint                  Minimum validator index in HD path range (incl.)
      --withdrawals-mnemonic string      Mnemonic to use for BLS withdrawal creds. Withdrawal accounts are assumed to have standard paths relative to validators.
```

`to_execution_address` is printed with its EIP-55 checksum.

### `pubkeys`

```
List pubkeys of the given range of validators. Output encoded as one pubkey per line.

Usage:
  eth2-val-tools pubkeys [flags]

Flags:
  -h, --help                         help for pubkeys
      --max-parallel int             Configure maximum number of worker routines doing parallel work. (default 32)
      --source-max uint              Maximum validator index in HD path range (excl.)
      --source-min uint              Minimum validator index in HD path range (incl.)
      --validators-mnemonic string   Mnemonic to use for validators.
```

Example, list pubkeys (for a random new mnemonic), account range `[42, 123)`:
```shell
eth2-val-tools pubkeys --validators-mnemonic="$(eth2-val-tools mnemonic)" --source-min=42 --source-max=123
```

### `pq-seeds`

Derives the post-quantum seeds of validators or builders from a mnemonic, following [ERC-8517](https://github.com/ethereum/ERCs/blob/master/ERCS/erc-8517.md).
The account seed is the key at path `m/5326/3600/<chain_id>/<role>/<account>`, the leanXMSS seed and the VRF seed are expanded from it. Builders have no VRF seed.

```
Derive ERC-8517 post-quantum seeds (account seed, leanXMSS seed, VRF seed) for the given range of accounts. 1 json-encoded entry per line.

Usage:
  eth2-val-tools pq-seeds [flags]

Flags:
      --as-json-list        If the json datas should be wrapped with brackets and separated with commas, like a json list.
      --chain-id uint       EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 for mainnet.
  -h, --help                help for pq-seeds
      --mnemonic string     Mnemonic to derive the post-quantum seeds from.
      --passphrase string   Optional BIP-39 passphrase of the mnemonic.
      --role string         Role of the accounts: validator or builder. Builders have no VRF seed. (default "validator")
      --source-max uint     Maximum account index in HD path range (excl.)
      --source-min uint     Minimum account index in HD path range (incl.)
```

Example, validator seeds on Hoodi, account range `[0, 2)`:
```shell
eth2-val-tools pq-seeds --mnemonic="$(eth2-val-tools mnemonic)" --chain-id=560048 --source-min=0 --source-max=2
```

### `pq-keys`

Generates everything a post-quantum network needs for a range of accounts of a mnemonic, with the seeds of [ERC-8517](https://github.com/ethereum/ERCs/blob/master/ERCS/erc-8517.md). Needs a build with cgo.

**This is slow.** Every validator has a VRF tree of `2^31` leaves, which takes `3 * 2^31` (6.4 billion) hashes, two per leaf and one per inner node: minutes per validator on all cores of a fast machine, hours for a few hundred validators. Generate the keys of a network once, ahead of time, and hand the files to the tools that need them. A run that is stopped can be started again with the same `--out-loc`: finished VRF trees and keystores are kept. `--vrf=false` skips the VRF trees. Builders have no VRF tree.

The VRF trees are hashed on the GPUs of the machine when it has any, see [GPU](#gpu). `--gpu` is `auto` by default and falls back to the CPU.

```
Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, leanXMSS public keys, VRF roots and VRF tree states. SLOW: every validator's VRF tree takes minutes.

Usage:
  eth2-val-tools pq-keys [flags]

Flags:
      --chain-id uint       EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 for mainnet.
      --gpu string          GPUs to hash the VRF trees on: auto (all GPUs of the first of metal, cuda and opencl this machine has, else the cpu), off, all, metal, cuda, opencl, or devices like cuda:0,opencl:1 (see the devices command). (default "auto")
  -h, --help                help for pq-keys
      --keystores           Write an ERC-8519 keystore and its password for every account. (default true)
      --max-parallel int    Configure maximum number of worker routines deriving public keys. (default 32)
      --mnemonic string     Mnemonic to derive the post-quantum seeds from.
      --out-loc string      Path of the output data: the key files, and the keys and secrets dirs of the keystores. An existing output is completed, not overwritten. (default "assigned_data")
      --passphrase string   Optional BIP-39 passphrase of the mnemonic.
      --role string         Role of the accounts: validator or builder. Builders have no VRF tree. (default "validator")
      --source-max uint     Maximum account index in HD path range (excl.)
      --source-min uint     Minimum account index in HD path range (incl.)
      --vrf                 Hash the VRF tree of every validator, for its VRF root and its VRF tree state. Disable to only get public keys and keystores. (default true)
      --xmss-cache          Write the leanXMSS tree cache of every account: its top tree and the two bottom trees it signs in first, which a validator client loads instead of building them. (default true)
```

`--chain-id` is required. On success the path of the `<name>.bin` file is printed to stdout.

Example, the first 4 validators of a mnemonic on Hoodi:
```shell
eth2-val-tools pq-keys --mnemonic="$(eth2-val-tools mnemonic)" --chain-id=560048 --source-min=0 --source-max=4 --out-loc=pq_keys
```

#### Output files

Written to `--out-loc`, with `<name>` being `<mnemonic fingerprint>-<chain_id>-<role>` and the fingerprint the first 8 bytes of `sha256("leanxmss-erc8517-keys" | BIP-39 seed)` in hex:

- `keys/0x<pubkey>/voting-keystore.json`: the [ERC-8519](https://github.com/ethereum/ERCs/blob/master/ERCS/erc-8519.md) keystore of the account seed, and `secrets/0x<pubkey>`: its password, with mode `0600`.
- `<name>.bin`: 64 bytes per account, at offset `64 * account`: the leanXMSS public key, then the VRF root (zero for builders). This is the layout of the key cache of `eth-beacon-genesis`.
- `<name>.vrf`, validators only: 1028 bytes per account, at offset `1028 * account`: the VRF root, 4 zero bytes, then the 31 siblings of leaf 0 from the bottom up, the state a validator client starts from at slot 0.
- `<name>.xmss`: 14696 bytes per account, at offset `14696 * account`: the leanXMSS tree cache of the key as leanVM's `CacheBytes` returns it, with the top tree and the bottom trees of leaves `2^15` and `2^15 + 2^29 + 2^30`, which a validator client loads instead of building the trees.

The record files are indexed by account number, not by position in the range: a run over accounts `[1000, 1010)` writes at the offsets of accounts 1000 to 1009, and the file is sparse below them.

#### Timing

Approximate times for 10,000 validators, from runs of 64 to 256 accounts. These were measured with the previous implementation ([protolambda/eth2-val-tools](https://github.com/protolambda/eth2-val-tools)), which runs the same kernels. They have not been measured again with this repository.

| Machine | Public keys | Public keys and tree caches | VRF trees | Total |
| --- | --- | --- | --- | --- |
| 32 threads (Ryzen 9 9950X3D), NVIDIA RTX 5090 | 3 min | 9 min | 2.9 h (1.03 s each) | 2.9 h |
| 18 cores (Apple M5 Max), its GPU | 25 min | 1.3 h | 14 to 20 h (5 to 7 s each) | 14 to 20 h |
| 18 cores (Apple M5 Max), CPU only | 25 min | 1.3 h | 13.5 days (2 min each) | 2 weeks |

With a GPU, the public keys and tree caches are built on the CPU while the GPU hashes the VRF trees, so a run takes as long as the VRF trees. Without one, they are built first, then the VRF trees one after the other. Writing the keystores adds less than a minute.

### `devices`

```
List the GPUs pq-keys can hash VRF trees on, by the names its --gpu flag takes, and the GPU backends that cannot be used.

Usage:
  eth2-val-tools devices [flags]

Flags:
  -h, --help       help for devices
      --selftest   Open every GPU and hash a small VRF tree on it, which is checked against the cpu.
```

Example, a Linux machine with one NVIDIA GPU, which is reachable through CUDA and through OpenCL:
```
$ eth2-val-tools devices
cuda:0    NVIDIA GeForce RTX 3090  24103 MiB
opencl:0  NVIDIA GeForce RTX 3090  24103 MiB
no metal gpu: metal needs a macOS build with cgo

$ eth2-val-tools devices --selftest
cuda:0    NVIDIA GeForce RTX 3090  24103 MiB  ok
opencl:0  NVIDIA GeForce RTX 3090  24103 MiB  ok
no metal gpu: metal needs a macOS build with cgo
```

### `version`

```
Print the version of this build and what it supports

Usage:
  eth2-val-tools version [flags]

Flags:
  -h, --help   help for version
```

Prints the version, commit and build time, the Go version and platform, and whether the build can derive leanXMSS keys (`leanXMSS: yes`, or `no (built without cgo)`).

## GPU

`pq-keys` hashes the VRF trees on GPUs. Nothing else in the tool uses a GPU.

### Backends

| Backend | GPUs | Needs | Kernel |
| --- | --- | --- | --- |
| `cuda` | NVIDIA, Linux and Windows | The NVIDIA driver (`libcuda.so.1`, `nvcuda.dll`). No CUDA toolkit. | Shipped compiled inside the binary: machine code for `sm_50` to `sm_120`, plus PTX for newer GPUs |
| `opencl` | Any GPU with an OpenCL 1.2 driver: AMD, Intel, NVIDIA | The vendor's OpenCL ICD and the ICD loader (`libOpenCL.so.1`, `OpenCL.dll`) | Compiled by the driver on first use, then cached |
| `metal` | Apple, macOS | A build with cgo | Compiled by Metal when the GPU is opened |

The drivers are loaded when the tool runs. The same binary works on a machine without a GPU or without a driver, and uses the CPU there.

OpenCL caches the compiled program per device, driver version and kernel source in `eth2-val-tools/opencl` under the user cache directory (`~/.cache` on Linux, or `$XDG_CACHE_HOME`). The directory can be deleted at any time. OpenCL is off on macOS, where Apple has deprecated it and Metal is the backend: `ETH2_VAL_TOOLS_OPENCL_DARWIN=1` turns it on. Only GPU devices are listed. `ETH2_VAL_TOOLS_OPENCL_CPU=1` also lists CPU devices such as pocl, which is meant for tests.

### Selecting GPUs

[`devices`](#devices) lists the GPUs by the names `--gpu` takes, and says why a backend has none.

| `--gpu` | Selects |
| --- | --- |
| `auto` (default) | All GPUs of the first of `metal`, `cuda`, `opencl` that has any. No GPU: the CPU. |
| `off` | No GPU, the CPU hashes the trees |
| `all` | All GPUs of all backends. The OpenCL device of an NVIDIA GPU is left out when CUDA lists GPUs, so that no GPU is used twice. |
| `cuda`, `opencl`, `metal` | All GPUs of that backend |
| `cuda:0`, `opencl:1`, ... | One GPU |
| `cuda:0,cuda:2`, `cuda,opencl:1`, ... | A comma-separated list of backends and GPUs. `auto` and `off` cannot be combined with others. |

With `auto` and `all`, a GPU that cannot be opened is skipped with a warning. A backend or GPU that is named must exist and must open, otherwise the run stops with an error.

Several GPUs are used in parallel, each hashing one tree at a time. While GPUs hash, the CPU cores build the leanXMSS keys and tree caches.

### Verification

Every tree hashed on a GPU is checked against the CPU during key generation: its first subtree and its root are recomputed on the CPU and must match. `devices --selftest` opens every GPU, hashes a small tree on it and compares the result with the CPU, which is a quick way to test a driver setup before a long run.

### Memory

A GPU keeps a buffer of tree nodes whose size depends on the height of the subtrees each GPU thread hashes on its own. For the full tree depth of 31:

| Backend | Default subtree height | Tree buffer |
| --- | --- | --- |
| `cuda` | 6 | 2 GiB |
| `opencl` | 8 | 512 MiB |
| `metal` | 10 | 128 MiB |

If the buffer does not fit, hashing fails with an error that says how much is needed and names the flag to raise. The hidden flag `--gpu-subtree-height` of `pq-keys` (1 to 16) sets it: each step up halves the buffer. The flag also changes the throughput, and the defaults of OpenCL and Metal are not tuned for every GPU.

### Docker

The image has no CUDA or OpenCL packages. The NVIDIA container toolkit mounts the driver into the container:

```shell
docker run --rm --gpus all ghcr.io/ethpandaops/eth2-val-tools:latest devices
docker run --rm --gpus all -v "$PWD/pq_keys:/data" ghcr.io/ethpandaops/eth2-val-tools:latest \
  pq-keys --mnemonic="..." --chain-id=560048 --source-min=0 --source-max=4 --out-loc=/data
```

### Platform status

- CUDA and OpenCL are verified on Linux with an NVIDIA GPU. OpenCL also runs on pocl (CPU) in CI.
- OpenCL has not yet been run on AMD or Intel GPUs.
- The Metal backend is a port of the launcher of the previous implementation. It has not yet been run on a Mac in this repository.
- The Windows paths of CUDA and OpenCL compile, but have not been run on real hardware.

Run `devices --selftest` first on any of the unverified platforms, and please report the result.

## Keystore output

Clients structure their validator keys differently. `keystores` writes all of these below `--out-loc` in one run:

```
keys/0x<pubkey>/voting-keystore.json               Lighthouse, Lodestar
secrets/0x<pubkey>                                 Lighthouse, Nimbus
nimbus-keys/0x<pubkey>/keystore.json               Nimbus
teku-keys/0x<pubkey>.json                          Teku
teku-secrets/0x<pubkey>.txt                        Teku
lodestar-secrets/0x<pubkey>                        Lodestar
prysm/direct/accounts/all-accounts.keystore.json   Prysm
prysm/keymanageropts.json                          Prysm
pubkeys.json                                       all public keys
```

Public keys are hex encoded with the `0x` prefix everywhere. The keystores are [EIP-2335](https://eips.ethereum.org/EIPS/eip-2335) files with the `path` field set to an empty string, and one validator has the same keystore and the same passphrase in every layout. Files have mode `0644` so that a container running as another user can read them. `pubkeys.json` is a JSON array of the public keys in account order.

### Lighthouse

Lighthouse is key-centric, no wallets involved.

- `secrets`: one file per validator, named after the pubkey, with the passphrase of its keystore.
- `keys` (the equivalent of `.lighthouse/validators`): one directory per validator, named after the pubkey, with a `voting-keystore.json`. The file name is a requirement of Lighthouse.

If you use a custom `--datadir` value, a simple way to initialize your keys is to use the [automatic validator discovery](https://lighthouse-book.sigmaprime.io/validator-management.html#automatic-validator-discovery). Recursively copy your `secrets` directory into `$DATADIR` and every file from `keys` into `$DATADIR/validators`. Start the Lighthouse validator client with `--datadir $DATADIR`. If you start the validator client for the first time, you will need the `--init-slashing-protection` flag. After the first successful key discovery you can remove it.

### Nimbus

Nimbus expects a keys and a secrets directory like Lighthouse, both configurable, but each keystore is named `keystore.json` instead of `voting-keystore.json`. The `nimbus-keys` directory has this naming. The passphrases are the ones in `secrets`.

### Teku

Teku is also key-centric, but requires you to be explicit about finding keys, with a keystore file and a password file of the same name:

```
--validator-keys=teku-keys:teku-secrets
```

`teku-keys` has the keystores as `0x<pubkey>.json` without nesting, `teku-secrets` the passphrases as `0x<pubkey>.txt`.

### Lodestar

Lodestar is very similar to Lighthouse and Nimbus, but has 3 directories:
```
  --keystoresDir="{{keystores_relative_dir}}"
  --secretsDir="{{secrets_relative_dir}}"
  --validatorsDbDir="{{validators_db_relative_dir}}"
```

These directories are relative to the `--rootDir` directory.
The keystores dir is `keys`: pubkey-named directories, each with a `voting-keystore.json`.
The secrets dir is `lodestar-secrets`: pubkey-named files with the passphrases.
The validators-DB dir is managed by Lodestar and can be left empty.

### Prysm

Prysm does not load individual keystores. Its wallet is one file that holds all accounts:

- `prysm/direct/accounts/all-accounts.keystore.json`: an EIP-2335 keystore encrypted with `--prysm-pass`. Its content is not a single key but Prysm's account store, a JSON object with the two parallel lists `private_keys` and `public_keys` of all validators.
- `prysm/keymanageropts.json`: `{"direct_eip_version": "EIP-2335"}`, which tells Prysm what kind of wallet the directory is.

Use the `prysm` directory as the wallet directory of the Prysm validator client, with `--prysm-pass` as the wallet password. The accounts keystore is always encrypted with the regular PBKDF2 parameters, `--insecure` does not apply to it.

## Development

```shell
make build    # bin/eth2-val-tools, with cgo
make test     # go test -race ./...
make lint     # golangci-lint on the changes since origin/master
make check    # go vet, gofmt, tests, and a build without cgo
make docker   # ghcr.io/ethpandaops/eth2-val-tools:local, built from source
```

cgo is on by default and needs a C compiler. `CGO_ENABLED=0` builds and tests everywhere: it has no leanXMSS (`pq-keys` fails with a message that says so) and no Metal backend, everything else works. CUDA and OpenCL are bound with [purego](https://github.com/ebitengine/purego) and need neither cgo nor a toolkit, not at build time and not for the tests. The GPU tests skip on a machine without the matching GPU.

### GPU kernel

The kernel of CUDA and OpenCL is one source, in `internal/gpu/kernel`:

| File | Role |
| --- | --- |
| `platform.h`, `vrf.h` | The kernel, in the C subset that `nvcc`, OpenCL C 1.2 and a host C compiler accept |
| `vrf.cu` | CUDA entry points |
| `vrf.cl` | OpenCL entry points |
| `fatbin/vrf.fatbin.gz` | The compiled CUDA kernel, committed and embedded in the binary |
| `fatbin/SOURCE.sha256` | The hash of the sources the fatbin was built from |
| `Makefile`, `Dockerfile` | The CUDA build and the pinned toolchain it runs in |
| `hostkernel/` | Test package that compiles the kernel with the host C compiler (cgo) and runs it on the CPU |

The CUDA kernel is committed in compiled form, so that `go build` and `go install` give a CUDA-capable binary and nobody needs `nvcc` to build or test the tool. After a change to `platform.h`, `vrf.h` or `vrf.cu`:

```shell
make kernels-docker   # rebuilds fatbin/ in the pinned container, needs docker only
git add internal/gpu/kernel/fatbin
```

The build is reproducible. The toolchain is `internal/gpu/kernel/Dockerfile`: a CUDA 12.8 base image pinned by digest plus `nvcc` pinned by package version, about 45 seconds to build the first time. `make kernels-check` rebuilds the kernel in that container and compares it with the committed files: it needs docker only and runs in CI. A Go test in `internal/gpu/kernel` fails when the sources and `fatbin/SOURCE.sha256` disagree, so a kernel change without a rebuild does not pass `make test`. `make kernels` builds with a local `nvcc`, which is fine for experiments but gives a different fatbin with any other toolkit version: do not commit it.

`vrf.cl` is compiled by the OpenCL driver at run time and needs no rebuild. The Metal kernel is a separate port, `internal/gpu/metal/vrf.metal`, which Metal compiles at run time: a change to the shared kernel has to be made there too.

### Layout

```
main.go                  entry point
internal/
  cli/                   cobra commands, flags, output
  mnemonic/              BIP-39 mnemonics and seeds
  blskey/                EIP-2333/2334 BLS key derivation and signing
  signing/               domains and signing roots
  keystore/              EIP-2335 keystore entries
  walletdir/             keystore layouts of the clients
  deposit/               withdrawal credentials and deposit data
  blschange/             signed BLS-to-execution changes
  pq/
    erc8517/             post-quantum seeds
    erc8519/             post-quantum keystores
    xmss/                leanXMSS keys through leanVM (cgo), stub without cgo
    vrf/                 VRF tree, CPU hasher and GPU-device hasher
    keygen/              resumable pq-keys generator and its record files
  gpu/                   device contract, registry, --gpu selectors
    gputest/             conformance suite and pure-Go reference device
    kernel/              shared kernel source, CUDA build, committed fatbin
    cuda/                CUDA driver binding (purego)
    opencl/              OpenCL ICD binding (purego), program cache
    metal/               Metal launcher (cgo, Objective-C), stub elsewhere
```

Consensus types come from [ethpandaops/go-eth2-client](https://github.com/ethpandaops/go-eth2-client), hash tree roots from [pk910/dynamic-ssz](https://github.com/pk910/dynamic-ssz).

`internal/cli/testdata/golden` holds outputs captured from the previous implementation. The CLI tests compare against them, so a change to the output of a command shows up as a test failure.

## Coming from protolambda/eth2-val-tools

Commands, flags, outputs and file layouts are the same, so the tool can replace the old one in scripts.

Changed:

- `bls-address-change` prints `to_execution_address` EIP-55 checksummed instead of lowercase. This is the only change to an output.
- A reversed range (`--source-max` below `--source-min`) is an error.
- `--gpu` takes selectors (`all`, `opencl`, `cuda:1`, lists), and `auto` uses all GPUs of a backend instead of the first one. `auto`, `metal`, `cuda` and `off` keep their meaning.
- The image moved to `ghcr.io/ethpandaops/eth2-val-tools`, with the binary at `/app/eth2-val-tools`.
- The module is `github.com/ethpandaops/eth2-val-tools`.
- Consensus types come from `ethpandaops/go-eth2-client` and `pk910/dynamic-ssz` instead of `zrnt` and `ztyp`.
- The CUDA kernel is shipped for all GPU generations from `sm_50` on, not only as PTX, and the CUDA backend needs no cgo.

New:

- The `devices` and `version` commands.
- The global `--log-level` flag.
- The `opencl` backend, for AMD and Intel GPUs.
- `--max-parallel` on `deposit-data`, `pubkeys` and `bls-address-change`. The order of the output is unchanged.

Removed:

- The `legacy/` shell and Python scripts. They are still in the [old repository](https://github.com/protolambda/eth2-val-tools).

## License

MIT, see [`LICENSE`](./LICENSE) file.
