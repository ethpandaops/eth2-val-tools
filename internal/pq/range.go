// Package pq holds what the post-quantum key packages share: the range of indices a
// key is built over.
//
// A leanXMSS key is built over a range of leaf indices and a VRF key over a range of
// slots. The full range of 2^32 indices is the default ERC-8519 lifetime.
// A key pruned to a smaller range is built in a time proportional to the range, is only
// usable at the indices of the range, and is another key than the full one and than the
// key of any other range: its public key or root differs.
package pq

import (
	"fmt"
	"math"
	"math/bits"
	"strconv"
	"strings"
)

// fullRange is the text form of FullRange.
const fullRange = "full"

// Range is an inclusive range of leaf indices of a leanXMSS key, or of slots of a VRF
// key.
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
		return Range{}, fmt.Errorf("bad range %q: the first index is not a number below 2^32", s)
	}

	hi, err := strconv.ParseUint(strings.TrimSpace(last), 10, 32)
	if err != nil {
		return Range{}, fmt.Errorf("bad range %q: the last index is not a number below 2^32", s)
	}

	r := Range{First: uint32(lo), Last: uint32(hi)}
	if err := r.Validate(); err != nil {
		return Range{}, err
	}

	return r, nil
}

// Validate rejects a range whose last index is before its first.
func (r Range) Validate() error {
	if r.Last < r.First {
		return fmt.Errorf("bad range %d:%d: the last index is before the first", r.First, r.Last)
	}

	return nil
}

// Full reports whether the range is FullRange.
func (r Range) Full() bool {
	return r == FullRange
}

// Contains reports whether index is in the range.
func (r Range) Contains(index uint32) bool {
	return r.First <= index && index <= r.Last
}

// Size is the number of indices of a valid range, up to 2^32.
func (r Range) Size() uint64 {
	return uint64(r.Last) - uint64(r.First) + 1
}

// String is the form ParseRange reads.
func (r Range) String() string {
	if r.Full() {
		return fullRange
	}

	return fmt.Sprintf("%d:%d", r.First, r.Last)
}

// RangeFromLogLifetime returns the inclusive ERC-8519 interval for b.
func RangeFromLogLifetime(b uint8) (Range, error) {
	if b > 32 {
		return Range{}, fmt.Errorf("log lifetime %d is outside [0, 32]", b)
	}
	return Range{Last: uint32((uint64(1) << b) - 1)}, nil
}

// XMSSLogLifetime returns the pruned-key constructor argument accepted by leanVM.
func (r Range) XMSSLogLifetime() (uint8, error) {
	if err := r.Validate(); err != nil {
		return 0, err
	}
	b, ok := r.LogLifetime()
	if !ok {
		return 0, fmt.Errorf("leanXMSS range %s must cover 0 through 2^b-1 (b from 0 through 32)", r)
	}
	return b, nil
}

// LogLifetime reports whether this is the ERC-8519 interval [0, 2^b - 1]
// and returns b. Use 64-bit arithmetic for the full 2^32-element interval.
func (r Range) LogLifetime() (uint8, bool) {
	if r.First != 0 {
		return 0, false
	}
	size := uint64(r.Last) + 1
	if size&(size-1) != 0 {
		return 0, false
	}
	return uint8(bits.TrailingZeros64(size)), true
}
