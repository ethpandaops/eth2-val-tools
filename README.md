# eth2-val-tools

__*Warning: Use at your own RISK, this is all very EXPERIMENTAL*__

Validator key tooling for automated testnet deployments: BLS keystores for every consensus client, deposit data, BLS-to-execution changes, and the post-quantum keys of [ERC-8517](https://github.com/ethereum/ERCs/blob/master/ERCS/erc-8517.md) accounts, with the leanXMSS and VRF keys hashed on GPUs.

This is a rewrite of [protolambda/eth2-val-tools](https://github.com/protolambda/eth2-val-tools) with the same commands, flags and outputs, except for `pq-keys`, which follows leanVM. See [Coming from protolambda/eth2-val-tools](#coming-from-protolambdaeth2-val-tools) for the differences.

- [Install](#install)
- [Commands](#commands): [`keystores`](#keystores), [`mnemonic`](#mnemonic), [`deposit-data`](#deposit-data), [`bls-address-change`](#bls-address-change), [`pubkeys`](#pubkeys), [`pq-seeds`](#pq-seeds), [`pq-keys`](#pq-keys), [`pq-registration`](#pq-registration), [`devices`](#devices), [`version`](#version)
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
  devices            List the GPUs pq-keys can hash keys on, by the names its --gpu flag takes, and the GPU backends that cannot be used.
  help               Help about any command
  keystores          Build range of keystores for any target format
  mnemonic           Create a random mnemonic
  pq-keys            Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range of leanXMSS leaves and a range of VRF slots.
  pq-registration    Create the EIP-8483 post-quantum registration requests of a range of accounts: the leanXMSS public key, the VRF data of validators, the proof of possession and the calldata for the registration contract. 1 json-encoded entry per line.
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
The account seed is the final hardened child at `m/5326/3600/<chain_id>/<role>/<account>/<generation>`. Each generation yields a leanXMSS seed and, for validators, a VRF seed. All three PQ commands default to generation zero and include it in the path.

To rotate, increment `--generation` by one for the same account, network and role. The largest generation is `2147483647`. To restore, use the original generation, tree ranges and signing history. Record these with the account index and verify the recovered public key against the active registration before signing.

```
Derive ERC-8517 post-quantum seeds (account seed, leanXMSS seed, VRF seed) for the given range of accounts. 1 json-encoded entry per line.

Usage:
  eth2-val-tools pq-seeds [flags]

Flags:
      --as-json-list        If the json datas should be wrapped with brackets and separated with commas, like a json list.
      --chain-id uint       EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 for mainnet.
      --generation uint     ERC-8517 key generation (0 through 2147483647). Use the original generation to restore keys.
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

The tool uses [leanVM 0.27.1](https://github.com/leanEthereum/leanVM/releases/tag/bindings-v0.27.1). A full leanXMSS key has `2^32` leaves and a 40-byte public key (`P || root`). A full VRF tree covers `2^32` slots and has a 40-byte root.

With a supported XMSS lifetime, you can resume generation, export keystores, or register from native 0.25 records that include the ERC-8517 generation. Older formats differ. Version 0.24 stored the XMSS public key as `root || P`. Versions 0.23 and 0.19 used 36-byte and 32-byte keys and roots, respectively.

#### Ranges

Pass the network's `xmss_log_lifetime` and `vrf_log_lifetime` values directly as `--xmss-log-lifetime` and `--vrf-log-lifetime`. Each takes an integer from 0 through 32. For example, `--xmss-log-lifetime=2 --vrf-log-lifetime=3` gives four signing leaves and eight VRF slots, both starting at zero. A value of 0 selects just index zero, and 32 selects the full tree.

The equivalent `--xmss-leaves` interval must start at zero and contain a power of two leaves (or be `full`). leanVM 0.27 rejects other XMSS ranges, including those in older native key files. Native `--vrf-slots` still accepts any inclusive `first:last` range or `full`. Choose one form per tree. You can use a lifetime for XMSS and an explicit range for VRF, or vice versa.

- `full`, all `2^32` leaves or slots, is the default lifetime. A full leanXMSS key takes minutes per account on a fast GPU and hours on a slow one; without a GPU it takes more than a day on one core, in one call of leanVM that can be neither stopped nor continued. Its tree cache is 80 MiB. A full VRF key takes seconds per account on a GPU and minutes on a CPU.
- A key **pruned** to a smaller range is built in a time proportional to the range and is only usable at the leaves or slots of the range. It is **another key** than the full one and than the key of any other range: its public key or VRF root differs. This is what testnets use.

Use the ranges configured for the network. Its registered public keys and VRF roots depend on those ranges. Builders and validators generated with `--vrf=false` need only the XMSS setting.

The generation, leanVM release and tree ranges are recorded in `<name>.json`. Generation and registration check them before using stored keys. Use a fresh generation whenever the XMSS lifetime changes, including across output directories. Each XMSS seed must be used with exactly one lifetime.

A run that is stopped can be started again with the same `--out-loc` and the same ranges: finished leanXMSS keys, VRF keys and keystores are kept. A leanXMSS key of more than 4096 nodes (`2^22` leaves) that a GPU was hashing when the run stopped is continued where it stopped: the nodes of its tree cache are written to `<name>.xmss` as they are hashed, 4096 at a time, which needs `--xmss-cache`. Each such run of nodes is committed to storage and then named, with its hash, in a journal next to the tree caches, `<name>.xmss.<account>.part`, and only the runs the journal names are taken from the cache: a write that a crash tore is hashed again. The journal is removed when the key is done. A VRF key, and a leanXMSS key that leanVM was building, is made again from the start. `--vrf=false` skips the VRF keys. Builders have no VRF key.

Both keys are hashed on the GPUs of the machine when it has any, see [GPU](#gpu). `--gpu` is `auto` by default and falls back to the CPU, where the VRF keys are hashed on all cores and the leanXMSS keys are built by leanVM, `--max-parallel` at a time.

```
Generate the post-quantum keys of a range of accounts: ERC-8519 keystores, leanXMSS public keys and tree caches, VRF roots and VRF caches, over a range of leanXMSS leaves and a range of VRF slots.

Usage:
  eth2-val-tools pq-keys [flags]

Flags:
      --chain-id uint        EIP-155 chain ID (DEPOSIT_CHAIN_ID) of the network the keys are used on, e.g. 1 for mainnet.
      --devnet-pruning        Enable ERC-8519 pruned keystores on a development network. Each tree must cover 0 through 2^b-1. An explicit log lifetime below 32 enables pruning unless --devnet-pruning=false.
      --generation uint      ERC-8517 key generation (0 through 2147483647). Use the original generation to restore keys.
      --gpu string           GPUs to hash the leanXMSS and VRF keys on: auto (all GPUs of the first of metal, cuda and opencl this machine has, else the cpu), off, all, metal, cuda, opencl, or devices like cuda:0,opencl:1 (see the devices command). (default "auto")
  -h, --help                 help for pq-keys
      --keystores             Write ERC-8519 keystores and passwords. Enabled for full trees and supported development ranges when pruning is enabled. (default true)
      --max-parallel int     Maximum number of accounts processed concurrently during CPU leanXMSS generation and keystore export. (default 32)
      --mnemonic string      Mnemonic to derive the post-quantum seeds from.
      --out-loc string       Path of the output data: the key files, and the keys and secrets dirs of the keystores. An existing output is completed, not overwritten. (default "assigned_data")
      --passphrase string    Optional BIP-39 passphrase of the mnemonic.
      --role string          Role of the accounts: validator or builder. Builders have no VRF key. (default "validator")
      --source-max uint      Maximum account index in HD path range (excl.)
      --source-min uint      Minimum account index in HD path range (incl.)
      --vrf                  Hash the VRF key of every validator, for its VRF root and its VRF cache. Disable to generate validator public keys without keystores. (default true)
      --vrf-log-lifetime b    ERC-8519 log lifetime b (0 through 32). Use the first 2^b slots. Alternative to --vrf-slots.
      --vrf-slots string     Slots the VRF keys of validators are built over: first:last, both included, or full. The VRF root of an account depends on the range: use the range of the network. full uses the default lifetime and hashes 2^32 slots per account.
      --xmss-cache           Write the leanXMSS tree cache of every account, which a validator client loads instead of building the key. (default true)
      --xmss-leaves string   Leaves the leanXMSS keys are built over: 0:last (2^b leaves), or full. The public key of an account depends on the range: use the range of the network. full uses the default lifetime: minutes per account on a fast GPU, more than a day per account without one.
      --xmss-log-lifetime b   ERC-8519 log lifetime b (0 through 32). Use the first 2^b leaves. Alternative to --xmss-leaves.
```

Supply `--chain-id` and a lifetime or range for each tree you generate. On success the command prints the path of the `<name>.bin` file to stdout.

**Keystores.** A full-range account gets an [ERC-8519 keystore](https://eips.ethereum.org/EIPS/eip-8519) by default. Passing a log lifetime below 32 for either tree you generate enables development-network pruning. For example, `--xmss-log-lifetime=2 --vrf-log-lifetime=3` exports a pruned validator keystore. When using only inclusive ranges, add `--devnet-pruning` to export a pruned keystore. An explicit `--devnet-pruning=false` overrides the lifetime shortcut. Use `--keystores=false` for native-only generation. By default the tool exports one keystore per available CPU core in parallel. Set `--max-parallel` to limit the number of simultaneous exports, including when exporting from existing native records.

**Migration from the earlier drafts.** Adding the generation child changes the PQ keys even for generation zero. Generate new key records, keystores, caches and registrations from the mnemonic and passphrase in a fresh output directory. Renaming the old records or appending `/0` to an old path cannot migrate a key. Keep the signing history and registration of each active key with that key.

Example, four validators on a development network with chain ID 12345 and leanXMSS keys over the first `2^16` leaves and VRF keys over the first `2^20` slots:
```shell
eth2-val-tools pq-keys --mnemonic="$(eth2-val-tools mnemonic)" --chain-id=12345 --generation=0 --source-min=0 --source-max=4 \
  --xmss-log-lifetime=16 --vrf-log-lifetime=20 --out-loc=pq_keys
```

#### Output files

Written to `--out-loc`, with `<name>` being `<mnemonic fingerprint>-<chain_id>-<role>-g<generation>` and the fingerprint the first 8 bytes of `sha256("leanxmss-erc8517-keys" | BIP-39 seed)` in hex:

- `keys/0x<pubkey>/voting-keystore.json` holds the encrypted account seed. Its checksum binds the IV, ciphertext, XMSS public key, network, role and effective tree lifetimes. A validator also binds its VRF root. Omitted lifetimes each default to 32. Builders omit both VRF fields. The password is in `secrets/0x<pubkey>` with mode `0600`.
- Keystore exports include `voting-keystore.xmsscache` at level 13 when XMSS caching is enabled. Validators also get `voting-keystore.vrfcache` at level `ceil(vrf_log_lifetime / 2)`. Each 10-byte header holds the version, level and two little-endian uint32 range endpoints. The public nodes follow in index order.
- `<name>.json` records the generation, leanVM release and ranges, for example `{"generation":0,"pruned_keystores":true,"leanvm":"0.27","xmss_leaves":"0:65535","vrf_slots":"0:1048575"}`. The pruned-keystore flag records that stored registration requires the corresponding keystore and password. Builders omit `vrf_slots`.
- `<name>.bin`: 80 bytes per account, at offset `80 * account`: the 40-byte leanXMSS public key, then the 40-byte VRF root (zero for builders).
- `<name>.vrf`, validators only: one record per account: the 40-byte VRF root, then the cache of the VRF key as leanVM's `VrfKey.CacheBytes` returns it. A validator client loads the key from its VRF seed, the root and the cache (`VrfKeyFromCacheBytes`) instead of hashing the slots.
- `<name>.xmss`: one record per account: the tree cache of the leanXMSS key as leanVM's `XmssSecretKey.CacheBytes` returns it. A validator client loads the key from its leanXMSS seed, the public key and the cache (`XmssSecretKeyFromCacheBytes`) instead of building the tree.

Both native record caches start with the range of the key, the first and the last index as 4 little-endian bytes each, and hold no secret. Their size depends on the range alone:

| | Record | `0:65535` | `0:1048575` | `full` |
| --- | --- | --- | --- | --- |
| `<name>.xmss` | `8 + 20 * n` bytes, `n` the nodes of level 10 of the tree above the range: `last / 1024 - first / 1024 + 1` | 1288 bytes | 20488 bytes | 80 MiB |
| `<name>.vrf` | `40 + 8 + 40 * n` bytes, `n` the nodes of the layer at height `h` above the range, `h` half the bits of the number of slots, rounded up: `last / 2^h - first / 2^h + 1` | 10288 bytes | 41008 bytes | 2.5 MiB |

The record files are indexed by account number, not by position in the range of accounts: a run over accounts `[1000, 1010)` writes at the offsets of accounts 1000 to 1009, and the file is sparse below them.

#### Timing

Measured with this repository. The rows of leanVM `0.23.0-beta.3` were measured before the move to 160 bits and are stale: a leanXMSS one-time key now takes 266 Keccak permutations instead of 237, about 12% more, and a VRF key about 1% more.

| Key | Range | Machine | leanVM | Time per account |
| --- | --- | --- | --- | --- |
| leanXMSS | `2^16` leaves | one core of an Apple M5 Max, leanVM | `0.24` | 1.25 s |
| leanXMSS | `2^18` leaves | one core of an Apple M5 Max, leanVM | `0.24` | 4.9 s |
| leanXMSS | `full` | one core of an Apple M5 Max, leanVM | `0.24` | about 22 h (extrapolated from the smaller ranges, not run) |
| leanXMSS | `full` | Apple M5 Max, `metal` | `0.24` | about 17 min (extrapolated from `2^26` leaves in 16 s) |
| leanXMSS | `2^16` leaves | Apple M5 Max, `metal` | `0.24` | 31 ms (16 keys in 0.5 s) |
| VRF | `full` | Apple M5 Max, `metal` | `0.24` | 8.4 s |
| VRF | `full` | 18 threads of an Apple M5 Max, no GPU | `0.24` | 1.9 min |
| leanXMSS | `full` | NVIDIA RTX 3090, `cuda` | `0.24` | about 10 min (extrapolated from `2^26` leaves in 9.3 s) |
| leanXMSS | `2^16` leaves | NVIDIA RTX 3090, `cuda` | `0.24` | 29 ms (256 keys in 7.4 s) |
| VRF | `full` | NVIDIA RTX 3090, `cuda` | `0.24` | 4.8 s |
| VRF | `full` | NVIDIA RTX 3090, `opencl` | `0.24` | 4.7 s |
| leanXMSS | `2^16` leaves | one core of an Intel i9-14900K, leanVM | `0.23` | 1.5 s |
| leanXMSS | `2^18` leaves | one core of an Intel i9-14900K, leanVM | `0.23` | 5.9 s |
| leanXMSS | `full` | one core of an Intel i9-14900K, leanVM | `0.23` | about 27 h (extrapolated from the smaller ranges, not run) |
| leanXMSS | `full` | NVIDIA RTX 3090 | `0.23` | 9 min |
| leanXMSS | `full` | Apple M1 | `0.23` | about 2.4 h (extrapolated from 2 minutes of a run) |
| leanXMSS | `2^16` leaves | NVIDIA RTX 3090 | `0.23` | 35 ms (256 keys in 9 s) |
| VRF | `full` | NVIDIA RTX 3090, `cuda` | `0.23` | 5.3 s |
| VRF | `full` | NVIDIA RTX 3090, `opencl` | `0.23` | 5.1 s |
| VRF | `full` | Apple M1, `metal` | `0.23` | 90 s |
| VRF | `full` | 32 threads of an Intel i9-14900K, no GPU | `0.23` | 2.5 min |
| VRF | `2^20` slots | NVIDIA RTX 3090 | `0.23` | 10 to 30 ms |
| VRF | `2^20` slots | 32 threads of an Intel i9-14900K, no GPU | `0.23` | 40 ms |

A whole run for 256 validators with `--xmss-leaves=0:65535 --vrf-slots=0:1048575` takes 11 s on an Apple M5 Max with `metal` and 32 s without a GPU, and 7.4 s on an Intel i9-14900K with an RTX 3090 (`0.24`). With `0.23` it took 38 s on the i9-14900K alone, where it is the time of the leanXMSS keys.

A full leanXMSS key is `2^32` one-time keys of 266 Keccak permutations each. Keys over the full range for a large network are a matter of GPU time, about 10 minutes per account and RTX 3090, and of storage: the tree caches of 10,000 accounts are 781 GiB.

With a GPU, both kinds of keys are hashed on it in turn, the leanXMSS keys of a small range four at a time, while the CPU checks the nodes of the GPU. Without one, leanVM builds the leanXMSS keys `--max-parallel` at a time, one core each, and then the VRF keys are hashed one after the other, each on all cores.

Keys over a small range are hashed on the CPU even with a GPU. A GPU hashes whole subtrees of `2^10` slots of a VRF key or more, which only ranges of more than `2^18` slots have in their cached layer, and the nodes of a leanXMSS key that have all their `2^10` leaves in the range: a key over less than that is built by leanVM.

### `pq-registration`

Creates the requests of [EIP-8483](https://eips.ethereum.org/EIPS/eip-8483), with which a validator or a builder registers its post-quantum material at the registration contracts. Needs a build with cgo.

For every account it signs the proof of possession the contract checks with the leanXMSS key of the account: a leanXMSS signature at the first leaf of the range of the key of `keccak256(domain | uint256(chain_id) | bls_pubkey | xmss_pubkey) | 0^8`, with `domain = keccak256("leanXMSS registration proof of possession v1")`. The contract takes a proof at any leaf. The BLS public key is the signing key of the same account index of `--bls-mnemonic`, as [`pubkeys`](#pubkeys) lists it.

The first leaf signs the proof of possession and nothing else: a leaf that signs two different messages reveals the key. The same account on the same chain with the same BLS key always gives the same request, which is the same signature. A request for another BLS key is another message at that leaf: **never register one post-quantum key for two BLS keys.** The tool keeps no record of what a key has signed, and warns when `--bls-mnemonic` is given.

The keys come from one of two places:

- `--keys-loc` reads the native keys and ranges written by `pq-keys` for the requested generation. This is required for full XMSS trees. Keep the native XMSS cache generated by the default `--xmss-cache`. Keep the matching keystore and password for full-range and pruned keystore registrations. To register a stored pruned keystore, pass either a matching log lifetime below 32 or `--devnet-pruning`. The command checks the password, network, role, path, lifetimes, seed-derived XMSS parameter and registration fields before loading the signing cache. You can omit the lifetime and range flags when loading stored keys. If supplied, they must agree with the stored ranges.
- Without `--keys-loc`, supply each tree’s lifetime or range as for `pq-keys`. Registration builds the XMSS key and hashes the validator’s VRF tree on the CPU.

```
Create the EIP-8483 post-quantum registration requests of a range of accounts: the leanXMSS public key, the VRF data of validators, the proof of possession and the calldata for the registration contract. 1 json-encoded entry per line.

Usage:
  eth2-val-tools pq-registration [flags]

Flags:
      --as-json-list          If the json datas should be wrapped with brackets and separated with commas, like a json list.
      --bls-mnemonic string   Mnemonic of the BLS keys the registrations are for, account by account. Defaults to --mnemonic without its passphrase. A post-quantum key must only ever be registered for one BLS key: its proof of possession is signed at the first leaf of its range, and two proofs for two BLS keys reveal the post-quantum key.
      --chain-id uint         EIP-155 chain ID of the network: the chain level of the ERC-8517 paths, and the chain the proofs of possession are bound to.
      --devnet-pruning           Enable ERC-8519 pruned keystores on a development network. Each tree must cover 0 through 2^b-1. An explicit log lifetime below 32 enables pruning unless --devnet-pruning=false.
      --generation uint      ERC-8517 key generation (0 through 2147483647). Use the original generation to restore keys.
  -h, --help                  help for pq-registration
      --keys-loc string       Path of the output of pq-keys (its --out-loc) for these accounts. The keys are loaded from it instead of built again, over the ranges they were built over: the way to register keys over large ranges.
      --max-parallel int      Configure maximum number of worker routines doing parallel work. (default 32)
      --mnemonic string       Mnemonic to derive the post-quantum seeds from.
      --passphrase string     Optional BIP-39 passphrase of the mnemonic.
      --role string           Role of the accounts: validator or builder. Builders register no VRF data. (default "validator")
      --source-max uint         Maximum account index in HD path range (excl.)
      --source-min uint         Minimum account index in HD path range (incl.)
      --sweep-threshold uint16  Little-endian sweep threshold encoded in validator registration calldata (unused for builders).
      --vrf-log-lifetime b       ERC-8519 log lifetime b (0 through 32). Use the first 2^b slots. Alternative to --vrf-slots.
      --vrf-slots string        Slots the VRF keys of validators are built over: first:last, both included, or full. The VRF root of an account depends on the range: use the range of the network. full uses the default lifetime and hashes 2^32 slots per account. Not needed with --keys-loc.
      --xmss-leaves string      Leaves the leanXMSS keys are built over: 0:last (2^b leaves), or full. The public key of an account depends on the range: use the range of the network. full uses the default lifetime: minutes per account on a fast GPU, more than a day per account without one. The proof of possession is signed at the first leaf of the range. Not needed with --keys-loc.
      --xmss-log-lifetime b      ERC-8519 log lifetime b (0 through 32). Use the first 2^b leaves. Alternative to --xmss-leaves.
```

One JSON object per account is printed: `account`, `path`, `bls_pubkey`, `xmss_pubkey`, `vrf_data` (validators), `pq_data` (the 40-byte public key `P || root`, then for a validator the 40-byte VRF root), `sweep_threshold` (validators), `leaf_index`, `signature` (the leanXMSS signature as leanVM encodes it, which starts with the leaf index in 4 big-endian bytes) and `calldata`, which is `bls_pubkey | pq_data | LE16(sweep_threshold) | signature` for a validator (2394 bytes) and `bls_pubkey | pq_data | signature` for a builder (2352 bytes). The call is made from the withdrawal address of the validator, or the execution address of the builder, with the fee the contract asks for, a fixed 0.0005 ETH.

The layout is the one of the registration contracts of [ethereum/sys-asm#63](https://github.com/ethereum/sys-asm/pull/63) (`38c6ece0`). The tool makes no consolidation requests.

Example, the first 4 validators of a mnemonic on a devnet, with the keys of the `pq-keys` example:
```shell
eth2-val-tools pq-registration --mnemonic="..." --chain-id=12345 --generation=0 --xmss-log-lifetime=16 --source-min=0 --source-max=4 --keys-loc=pq_keys
```

### `devices`

```
List the GPUs pq-keys can hash keys on, by the names its --gpu flag takes, and the GPU backends that cannot be used.

Usage:
  eth2-val-tools devices [flags]

Flags:
  -h, --help       help for devices
      --selftest   Open every GPU and hash a small VRF key and a small leanXMSS key on it, which are checked against the cpu.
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

`pq-keys` hashes the VRF keys and the leanXMSS keys on GPUs. Nothing else in the tool uses a GPU.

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
| `off` | No GPU, the CPU hashes the keys |
| `all` | All GPUs of all backends. The OpenCL device of an NVIDIA GPU is left out when CUDA lists GPUs, so that no GPU is used twice. |
| `cuda`, `opencl`, `metal` | All GPUs of that backend |
| `cuda:0`, `opencl:1`, ... | One GPU |
| `cuda:0,cuda:2`, `cuda,opencl:1`, ... | A comma-separated list of backends and GPUs. `auto` and `off` cannot be combined with others. |

With `auto` and `all`, a GPU that cannot be opened is skipped with a warning. A backend or GPU that is named must exist and must open, otherwise the run stops with an error.

Several GPUs are used in parallel, each hashing its own accounts.

### Verification

A GPU hashes the nodes of the layer of the tree that the cache of a key holds; the CPU hashes the levels above them, and the nodes at the two ends of a range that are cut by it. Every result of a GPU is checked against the CPU during key generation: its first node, its last node and one node between them, which the nodes themselves pick, are hashed again on the CPU and must match. `devices --selftest` opens every GPU, hashes a small key of each kind on it and compares every node with the CPU, which is a quick way to test a driver setup before a long run.

For a leanXMSS key a GPU hashes the nodes of level 10 of its tree, which are the nodes of its tree cache, in jobs of up to 4096 nodes, `2^22` one-time keys. The same three nodes of every job are hashed again on the CPU, while the GPU hashes the next job, and a job is only written to the tree cache when they match. The leanXMSS tree is implemented in this repository for that, next to leanVM.

Both trees are checked against leanVM: the tests build keys over ranges of every shape with both and compare the public keys, the roots and the caches byte for byte.

### Memory

A GPU keeps a buffer of tree nodes whose size depends on the range and on the height of the subtrees each GPU thread hashes on its own. For a key over all slots:

| Subtree height | Tree buffer |
| --- | --- |
| 10 (default of `cuda`, `opencl` and `metal`) | 318 MiB |
| 11 | 159 MiB |
| 12 | 80 MiB |

The buffer of the leanXMSS keys is 201 MiB, for a job of 4096 nodes, whatever the range and the subtree height.

If the buffer does not fit, hashing fails with an error that says how much is needed and names the flag to raise. The hidden flag `--gpu-subtree-height` of `pq-keys` (10 to 16) sets it: each step up halves the buffer. The lowest height is 10, because the secrets of `2^10` slots come from one SHAKE256 call that a GPU thread reads from start to end. The flag also changes the throughput: 10 was the fastest of 10 to 14 on an RTX 3090.

### Docker

The image has no CUDA packages and only the OpenCL loader. The NVIDIA container toolkit (`nvidia-container-toolkit` on the host) mounts the driver into the container:

```shell
docker run --rm --gpus all ghcr.io/ethpandaops/eth2-val-tools:latest devices
docker run --rm --gpus all -v "$PWD/pq_keys:/data" ghcr.io/ethpandaops/eth2-val-tools:latest \
  pq-keys --mnemonic="..." --chain-id=12345 --generation=0 --devnet-pruning --source-min=0 --source-max=4 \
  --xmss-leaves=0:65535 --vrf-slots=0:1048575 --out-loc=/data
```

### Platform status

- CUDA and OpenCL are verified on Linux with an NVIDIA RTX 3090 (`0.24`). OpenCL also runs on pocl (CPU) in CI.
- OpenCL has not yet been run on AMD or Intel GPUs. With `ETH2_VAL_TOOLS_OPENCL_DARWIN=1` it runs on Apple's OpenCL, where the kernels of `0.24` are verified on an Apple M5 Max.
- Metal is verified on an Apple M1 (`0.23`) and an Apple M5 Max (`0.24`).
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
| `platform.h`, `vrf.h`, `xmss.h` | The kernel, in the C subset that `nvcc`, OpenCL C 1.2 and a host C compiler accept: the VRF tree and the tree of a leanXMSS key |
| `vrf.cu` | CUDA entry points |
| `vrf.cl` | OpenCL entry points |
| `fatbin/vrf.fatbin.gz` | The compiled CUDA kernel, committed and embedded in the binary |
| `fatbin/SOURCE.sha256` | The hash of the sources the fatbin was built from |
| `Makefile`, `Dockerfile` | The CUDA build and the pinned toolchain it runs in |
| `hostkernel/` | Test package that compiles the kernel with the host C compiler (cgo) and runs it on the CPU |

The CUDA kernel is committed in compiled form, so that `go build` and `go install` give a CUDA-capable binary and nobody needs `nvcc` to build or test the tool. After a change to `platform.h`, `vrf.h`, `xmss.h` or `vrf.cu`:

```shell
make kernels-docker   # rebuilds fatbin/ in the pinned container, needs docker only
git add internal/gpu/kernel/fatbin
```

The build is reproducible. The toolchain is `internal/gpu/kernel/Dockerfile`: a CUDA 12.8 base image pinned by digest plus `nvcc` pinned by package version, about 45 seconds to build the first time. `make kernels-check` rebuilds the kernel in that container and compares it with the committed files: it needs docker only and runs in CI. A Go test in `internal/gpu/kernel` fails when the sources and `fatbin/SOURCE.sha256` disagree, so a kernel change without a rebuild does not pass `make test`. `make kernels` builds with a local `nvcc`, which is fine for experiments but gives a different fatbin with any other toolkit version: do not commit it.

`vrf.cl` is compiled by the OpenCL driver at run time and needs no rebuild. The Metal kernel of the VRF tree is a separate port, `internal/gpu/metal/vrf.metal`, which Metal compiles at run time: a change to `vrf.h` has to be made there too. The Metal kernel of the leanXMSS tree is `xmss.h` itself, between `xmss_prelude.metal` and `xmss_entry.metal`.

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
    xmss/                leanXMSS keys through leanVM (cgo), stub without cgo; the tree of a key, CPU builder and GPU-device builder
    range.go             range of leaves or slots a key is built over
    vrf/                 VRF tree, CPU hasher and GPU-device hasher
    keygen/              resumable pq-keys generator, its record files and their reader
    registration/        EIP-8483 registration requests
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

Commands, flags, outputs and file layouts are the same, so the tool can replace the old one in scripts, except for `pq-keys`.

Changed:

- `pq-keys` makes the keys of leanVM `0.27.1`, the old tool those of `0.19`: public keys and VRF roots are 40 bytes instead of 32, keys are built over the ranges of the new required flags `--xmss-leaves` and `--vrf-slots`, the records of `<name>.bin` are 80 bytes, `<name>.vrf` and `<name>.xmss` hold the caches of leanVM in place of the tree state of slot 0 and the tree cache of 14696 bytes, and `<name>.json` is new. See [`pq-keys`](#pq-keys). Networks on leanVM `0.19` need the old tool.
- `bls-address-change` prints `to_execution_address` EIP-55 checksummed instead of lowercase. This is the only change to an output.
- A reversed range (`--source-max` below `--source-min`) is an error.
- `--gpu` takes selectors (`all`, `opencl`, `cuda:1`, lists), and `auto` uses all GPUs of a backend instead of the first one. `auto`, `metal`, `cuda` and `off` keep their meaning.
- The image moved to `ghcr.io/ethpandaops/eth2-val-tools`, with the binary at `/app/eth2-val-tools`.
- The module is `github.com/ethpandaops/eth2-val-tools`.
- Consensus types come from `ethpandaops/go-eth2-client` and `pk910/dynamic-ssz` instead of `zrnt` and `ztyp`.
- The CUDA kernel is shipped for all GPU generations from `sm_50` on, not only as PTX, and the CUDA backend needs no cgo.

New:

- The `devices`, `version` and `pq-registration` commands.
- The global `--log-level` flag.
- The `opencl` backend, for AMD and Intel GPUs.
- `--max-parallel` on `deposit-data`, `pubkeys` and `bls-address-change`. The order of the output is unchanged.

Removed:

- The `legacy/` shell and Python scripts. They are still in the [old repository](https://github.com/protolambda/eth2-val-tools).

## License

MIT, see [`LICENSE`](./LICENSE) file.
