// Package index implements the Phase-1 signed registry index client
// (workstream 1G; ARCHITECTURE.md §6 "Trust and installation sequence",
// docs/contracts/registry-schema.md, docs/contracts/store-layout.md §3.4).
//
// It verifies detached Minisign (Ed25519) signatures over exact bounded
// registry snapshot bytes with a PURE-GO implementation (crypto/ed25519 +
// golang.org/x/crypto/blake2b; no shelling out to the minisign binary,
// CGO_ENABLED=0), enforces the frozen 8-step trust & verification sequence
// (size bounds → signature → strict JSON → channel → schema → expiry →
// monotonicity/equivocation → revocations), and persists accepted channel
// history atomically into engineList.json through the 1A store manager.
package index

import (
	"bytes"
	"crypto/ed25519"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"

	"golang.org/x/crypto/blake2b"
)

// Hard size bounds, enforced before any unbounded read or parse
// (registry-schema.md §7/§8 step 1).
const (
	// MaxSnapshotBytes is the 4 MiB bound on a channel snapshot document.
	MaxSnapshotBytes = 4 * 1024 * 1024
	// MaxSignatureBytes is the 4 KiB bound on a detached signature file.
	MaxSignatureBytes = 4 * 1024
)

// Minisign wire-format constants (jedisct1/minisign src/minisign.h):
//
//	public key file:  "untrusted comment: <text>" line + base64(42 bytes)
//	                 = 2-byte alg "Ed" + 8-byte keyID + 32-byte Ed25519 key
//	signature file:   4 lines — untrusted comment, base64(74 bytes)
//	                 = 2-byte alg ("ED" prehashed-BLAKE2b-512 or "Ed"
//	                 legacy direct) + 8-byte keyID + 64-byte Ed25519 sig,
//	                 "trusted comment: <text>" line, base64(64 bytes)
//	                 global signature.
const (
	publicKeyBytes    = 42 // 2 alg + 8 keyID + 32 Ed25519 public key
	signatureBlockLen = 74 // 2 alg + 8 keyID + 64 Ed25519 signature
	globalSigLen      = 64 // Ed25519 signature length

	algEdLegacy  = "Ed" // direct Ed25519 signature over the raw message
	algEdPrehash = "ED" // Ed25519 signature over BLAKE2b-512(message)

	commentPrefix        = "untrusted comment: "
	trustedCommentPrefix = "trusted comment: "
)

var (
	// ErrMalformedPublicKey marks a public key file that is not the
	// standard 2-line Minisign Ed25519 format.
	ErrMalformedPublicKey = errors.New("index: malformed minisign public key")
	// ErrMalformedSignature marks a signature file that is not the
	// standard 4-line Minisign format (or violates its length bounds).
	ErrMalformedSignature = errors.New("index: malformed minisign signature")
)

// PublicKey is one trusted Minisign Ed25519 public key. KeyID is the
// 8-byte key identifier stored in the public key file; a signature whose
// block carries a different keyID can never verify against this key.
type PublicKey struct {
	KeyID [8]byte
	Key   ed25519.PublicKey // exactly 32 bytes
}

// HexKeyID returns the key identifier as 16 lowercase hex characters
// (the identifier printed in the public key file's comment line).
func (k PublicKey) HexKeyID() string {
	const hexDigits = "0123456789abcdef"
	out := make([]byte, 16)
	for i, b := range k.KeyID {
		out[2*i] = hexDigits[b>>4]
		out[2*i+1] = hexDigits[b&0x0f]
	}
	return string(out)
}

// ParsePublicKey parses the standard 2-line Minisign Ed25519 public key
// format: an "untrusted comment: <text>" line followed by one base64 line
// decoding to exactly 42 bytes (2-byte alg "Ed" + 8-byte keyID + 32-byte
// Ed25519 public key).
func ParsePublicKey(data []byte) (PublicKey, error) {
	var key PublicKey
	lines, err := splitMinisignLines(data, 2)
	if err != nil {
		return key, fmt.Errorf("%w: %v", ErrMalformedPublicKey, err)
	}
	if !strings.HasPrefix(lines[0], commentPrefix) ||
		strings.TrimSpace(strings.TrimPrefix(lines[0], commentPrefix)) == "" {
		return key, fmt.Errorf("%w: first line must start with %q and carry text", ErrMalformedPublicKey, commentPrefix)
	}
	raw, err := base64.StdEncoding.DecodeString(lines[1])
	if err != nil {
		return key, fmt.Errorf("%w: invalid base64 public key payload: %v", ErrMalformedPublicKey, err)
	}
	if len(raw) != publicKeyBytes {
		return key, fmt.Errorf("%w: public key payload is %d bytes, want %d", ErrMalformedPublicKey, len(raw), publicKeyBytes)
	}
	if string(raw[:2]) != algEdLegacy {
		return key, fmt.Errorf("%w: unsupported public key algorithm %q, want %q (Ed25519)", ErrMalformedPublicKey, string(raw[:2]), algEdLegacy)
	}
	copy(key.KeyID[:], raw[2:10])
	key.Key = ed25519.PublicKey(raw[10:42])
	return key, nil
}

// Signature is one parsed detached Minisign signature file.
type Signature struct {
	Alg            [2]byte // "ED" (prehashed) or "Ed" (legacy direct)
	KeyID          [8]byte
	Sig            [64]byte // Ed25519 signature over the message (or its digest)
	TrustedComment string
	GlobalSig      [64]byte // Ed25519 signature over Sig || TrustedComment
}

// ParseSignature parses the 4-line Minisign signature format and enforces
// the 4 KiB signature-file bound. It does NOT verify anything; use
// VerifyMinisign for that.
func ParseSignature(data []byte) (Signature, error) {
	var sig Signature
	if len(data) > MaxSignatureBytes {
		return sig, fmt.Errorf("%w: signature file is %d bytes, exceeds the %d-byte bound", ErrSizeExceeded, len(data), MaxSignatureBytes)
	}
	lines, err := splitMinisignLines(data, 4)
	if err != nil {
		return sig, fmt.Errorf("%w: %v", ErrMalformedSignature, err)
	}
	if !strings.HasPrefix(lines[0], commentPrefix) ||
		strings.TrimSpace(strings.TrimPrefix(lines[0], commentPrefix)) == "" {
		return sig, fmt.Errorf("%w: first line must start with %q and carry text", ErrMalformedSignature, commentPrefix)
	}
	block, err := base64.StdEncoding.DecodeString(lines[1])
	if err != nil {
		return sig, fmt.Errorf("%w: invalid base64 signature block: %v", ErrMalformedSignature, err)
	}
	if len(block) != signatureBlockLen {
		return sig, fmt.Errorf("%w: signature block is %d bytes, want %d", ErrMalformedSignature, len(block), signatureBlockLen)
	}
	alg := string(block[:2])
	if alg != algEdPrehash && alg != algEdLegacy {
		return sig, fmt.Errorf("%w: unsupported signature algorithm %q, want %q or %q", ErrMalformedSignature, alg, algEdPrehash, algEdLegacy)
	}
	copy(sig.Alg[:], block[:2])
	copy(sig.KeyID[:], block[2:10])
	copy(sig.Sig[:], block[10:74])
	if !strings.HasPrefix(lines[2], trustedCommentPrefix) {
		return sig, fmt.Errorf("%w: third line must start with %q", ErrMalformedSignature, trustedCommentPrefix)
	}
	trusted := strings.TrimSpace(strings.TrimPrefix(lines[2], trustedCommentPrefix))
	if trusted == "" {
		return sig, fmt.Errorf("%w: trusted comment is empty", ErrMalformedSignature)
	}
	sig.TrustedComment = trusted
	global, err := base64.StdEncoding.DecodeString(lines[3])
	if err != nil {
		return sig, fmt.Errorf("%w: invalid base64 global signature: %v", ErrMalformedSignature, err)
	}
	if len(global) != globalSigLen {
		return sig, fmt.Errorf("%w: global signature is %d bytes, want %d", ErrMalformedSignature, len(global), globalSigLen)
	}
	copy(sig.GlobalSig[:], global)
	return sig, nil
}

// VerifiedSig reports which trusted key authorized a signature.
type VerifiedSig struct {
	// KeyID is the 8-byte identifier of the trusted public key that
	// verified the signature (overlapping key rotation: any single key
	// authorizes).
	KeyID [8]byte
}

// HexKeyID returns the verifying key's identifier as 16 hex characters.
func (v VerifiedSig) HexKeyID() string {
	const hexDigits = "0123456789abcdef"
	out := make([]byte, 16)
	for i, b := range v.KeyID {
		out[2*i] = hexDigits[b>>4]
		out[2*i+1] = hexDigits[b&0x0f]
	}
	return string(out)
}

// VerifyMinisign verifies a detached Minisign signature over message
// against any of the trusted public keys (overlapping key rotation: keys
// whose 8-byte keyID matches the signature block are tried; any single
// success authorizes). Enforces the 4 MiB message and 4 KiB signature
// bounds, and ALWAYS verifies the global (trusted-comment) signature:
//
//	ed25519.Verify(pub, sig || trustedComment, globalSig)
//
// For "ED" (prehashed) signatures the message is BLAKE2b-512 hashed first
// (pure Go, golang.org/x/crypto/blake2b); for "Ed" (legacy) signatures the
// raw message is verified directly. Any malformed input, keyID mismatch or
// verification failure returns ErrSignatureInvalid.
func VerifyMinisign(keys []PublicKey, message []byte, sigData []byte) (VerifiedSig, error) {
	if len(keys) == 0 {
		return VerifiedSig{}, fmt.Errorf("%w: no trusted public keys provided", ErrSignatureInvalid)
	}
	if len(message) > MaxSnapshotBytes {
		return VerifiedSig{}, fmt.Errorf("%w: message is %d bytes, exceeds the %d-byte bound", ErrSizeExceeded, len(message), MaxSnapshotBytes)
	}
	if len(sigData) > MaxSignatureBytes {
		return VerifiedSig{}, fmt.Errorf("%w: signature file is %d bytes, exceeds the %d-byte bound", ErrSizeExceeded, len(sigData), MaxSignatureBytes)
	}
	sig, err := ParseSignature(sigData)
	if err != nil {
		return VerifiedSig{}, fmt.Errorf("%w: %v", ErrSignatureInvalid, err)
	}
	for _, key := range keys {
		if key.KeyID != sig.KeyID {
			continue // signature block targets a different key
		}
		if !verifySignatureBlock(key, sig, message) {
			continue
		}
		// The global signature always covers the 64-byte signature plus
		// the trusted comment (minisign semantics: no NUL terminator).
		payload := make([]byte, 0, 64+len(sig.TrustedComment))
		payload = append(payload, sig.Sig[:]...)
		payload = append(payload, sig.TrustedComment...)
		if !ed25519.Verify(key.Key, payload, sig.GlobalSig[:]) {
			continue
		}
		return VerifiedSig{KeyID: key.KeyID}, nil
	}
	return VerifiedSig{}, fmt.Errorf("%w: signature verification failed for all %d trusted key(s)", ErrSignatureInvalid, len(keys))
}

// verifySignatureBlock verifies the 64-byte Ed25519 signature against the
// message under the signature's algorithm: "ED" prehashes the message with
// BLAKE2b-512 first, "Ed" verifies the raw message directly.
func verifySignatureBlock(key PublicKey, sig Signature, message []byte) bool {
	switch string(sig.Alg[:]) {
	case algEdPrehash:
		digest := blake2b.Sum512(message)
		return ed25519.Verify(key.Key, digest[:], sig.Sig[:])
	case algEdLegacy:
		return ed25519.Verify(key.Key, message, sig.Sig[:])
	default:
		return false
	}
}

// splitMinisignLines splits a Minisign text file into exactly want lines,
// tolerating a single trailing newline. Any other shape is an error.
func splitMinisignLines(data []byte, want int) ([]string, error) {
	trimmed := bytes.TrimRight(data, "\r\n")
	if len(trimmed) == 0 {
		return nil, errors.New("empty file")
	}
	lines := strings.Split(string(trimmed), "\n")
	if len(lines) != want {
		return nil, fmt.Errorf("expected %d lines, got %d", want, len(lines))
	}
	for i := range lines {
		lines[i] = strings.TrimRight(lines[i], "\r")
		if strings.TrimSpace(lines[i]) == "" {
			return nil, fmt.Errorf("line %d is empty", i+1)
		}
	}
	return lines, nil
}
