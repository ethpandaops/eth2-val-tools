// Package mnemonic generates BIP-39 mnemonics and turns them into BIP-39 seeds.
package mnemonic

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tyler-smith/go-bip39"
)

// EntropyBits is the entropy of a generated mnemonic: 256 bits give 24 words.
const EntropyBits = 256

// ErrInvalid is returned for a mnemonic that is not a valid BIP-39 mnemonic:
// a wrong number of words, a word that is not in the word list or a bad checksum.
var ErrInvalid = errors.New("mnemonic is not valid")

// Generate returns a new random 24-word BIP-39 mnemonic.
func Generate() (string, error) {
	entropy, err := bip39.NewEntropy(EntropyBits)
	if err != nil {
		return "", fmt.Errorf("cannot get 256 bits of entropy: %w", err)
	}

	mnemonic, err := bip39.NewMnemonic(entropy)
	if err != nil {
		return "", fmt.Errorf("cannot create mnemonic: %w", err)
	}

	return mnemonic, nil
}

// Seed returns the 64-byte BIP-39 seed of a mnemonic and an optional passphrase.
//
// Whitespace around the mnemonic is removed first. Whitespace between the words is
// part of the seed, as it always was in this tool: the mnemonic is not normalized.
// It returns ErrInvalid if the mnemonic does not validate.
func Seed(mnemonic, passphrase string) ([]byte, error) {
	mnemonic = strings.TrimSpace(mnemonic)
	if !bip39.IsMnemonicValid(mnemonic) {
		return nil, ErrInvalid
	}

	return bip39.NewSeed(mnemonic, passphrase), nil
}
