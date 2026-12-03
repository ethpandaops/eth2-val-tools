// Package xmss derives leanXMSS public keys and tree caches from ERC-8517 xmss seeds.
//
// The work is done by leanVM, which needs cgo. A build without cgo still compiles: it has
// Supported == false and every function returns ErrUnsupported.
package xmss

import "errors"

// CacheSize is the length in bytes of the tree cache PublicKeyAndCache returns: the top
// tree and two bottom trees.
const CacheSize = 14696

// ErrUnsupported is returned by every function of a build without cgo.
var ErrUnsupported = errors.New("this build has no leanXMSS support: rebuild with cgo")
