# Golden fixtures

Output of the old tool (`protolambda/eth2-val-tools`, branch `bbusa/erc-8517-pq-seeds`, commit `b02566f`), built with `go build -o bin/eth2-val-tools-old .`.
`cases.json` lists every case: the exact argument list, the files holding the captured stdout and stderr (empty string when the stream was empty) and the exit code. Stdout bytes are stored unchanged.
The only mnemonic used is the public BIP-39 test vector `abandon abandon ... about` (never fund it).
`deposit_data_0xb0*.stdout` are not from the old tool, which signed builder deposits under `DOMAIN_DEPOSIT`: they are the output of this tool, which signs them under `DOMAIN_BUILDER_DEPOSIT`.
`bls_address_change*.stdout` keep the old lowercase `to_execution_address`; the new tool prints it EIP-55 checksummed.
`mnemonic` and `keystores` have no cases because their output is random; `keystores_tree.txt` records only the layout and file modes of a `keystores` run (command in its first line, umask 0002, where the old tool creates directories with mode 0777 before umask).
To regenerate, rebuild the old binary and rerun each `args` entry of `cases.json`, writing stdout and stderr to the named files.
