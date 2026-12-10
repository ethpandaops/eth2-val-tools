// Package xmss derives leanXMSS public keys and tree caches from ERC-8517 xmss seeds, and
// signs with them.
//
// A key is built over a range of leaf indices. The key of the full range, all 2^32 leaves,
// is the one of the specification and takes hours to build; a key pruned to a smaller range
// is built in a time proportional to the range, signs at the leaves of the range only, and
// has another public key than the full key and than the key of any other range.
//
// The work is done by leanVM, which needs cgo. A build without cgo still compiles: it has
// Supported == false and every function returns ErrUnsupported.
package xmss

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

const (
	// PublicKeySize is the length in bytes of a leanXMSS public key.
	PublicKeySize = 36
	// MessageSize is the length in bytes of the message a leanXMSS key signs.
	MessageSize = 36
	// SignatureSize is the length in bytes of a leanXMSS signature.
	SignatureSize = 1894

	fullRange = "full"
)

// ErrUnsupported is returned by every function of a build without cgo.
var ErrUnsupported = errors.New("this build has no leanXMSS support: rebuild with cgo")

// Range is an inclusive range of leaf indices of a leanXMSS key, or of slots of a VRF key.
type Range struct {
	First uint32
	Last  uint32
}

// FullRange is the range of all 2^32 indices: the key of the specification.
var FullRange = Range{First: 0, Last: math.MaxUint32}

// ParseRange parses "first:last", both included, or "full".
func ParseRange(s string) (Range, error) {
	if strings.EqualFold(strings.TrimSpace(s), fullRange) {
		return FullRange, nil
	}

	first, last, ok := strings.Cut(s, ":")
	if !ok {
		return Range{}, fmt.Errorf("bad range %q: want first:last or %s", s, fullRange)
	}

	lo, err := strconv.ParseUint(strings.TrimSpace(first), 10, 32)
	if err != nil {
		return Range{}, fmt.Errorf("bad range %q: bad first index", s)
	}

	hi, err := strconv.ParseUint(strings.TrimSpace(last), 10, 32)
	if err != nil {
		return Range{}, fmt.Errorf("bad range %q: bad last index", s)
	}

	if hi < lo {
		return Range{}, fmt.Errorf("bad range %q: the last index is before the first", s)
	}

	return Range{First: uint32(lo), Last: uint32(hi)}, nil
}

// Full reports whether the range is FullRange.
func (r Range) Full() bool {
	return r == FullRange
}

// Contains reports whether index is in the range.
func (r Range) Contains(index uint32) bool {
	return r.First <= index && index <= r.Last
}

// Validate rejects a range whose last index is before its first.
func (r Range) Validate() error {
	if r.Last < r.First {
		return fmt.Errorf("bad range %d:%d: the last index is before the first", r.First, r.Last)
	}

	return nil
}

// String is the form ParseRange reads.
func (r Range) String() string {
	if r.Full() {
		return fullRange
	}

	return fmt.Sprintf("%d:%d", r.First, r.Last)
}
