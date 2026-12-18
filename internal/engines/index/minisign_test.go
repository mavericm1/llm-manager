package index

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"testing"

	"golang.org/x/crypto/blake2b"
)

// Fixture paths (workstream 0B, TEST-ONLY keys — see
// testdata/registry/README.md).
const (
	fixtureDir       = "../../../testdata/registry"
	trustedPubPath   = fixtureDir + "/test-signing.pub"
	untrustedPubPath = fixtureDir + "/test-untrusted.pub"
	validDir         = fixtureDir + "/valid"
	invalidDir       = fixtureDir + "/invalid"
	snapshot1Path    = validDir + "/stable-snapshot-1.json"
	snapshot1SigPath = validDir + "/stable-snapshot-1.json.minisig"
	snapshot2Path    = validDir + "/stable-snapshot-2.json"
	snapshot2SigPath = validDir + "/stable-snapshot-2.json.minisig"
	experimentalPath = validDir + "/experimental-snapshot-1.json"
	experimentalSig  = validDir + "/experimental-snapshot-1.json.minisig"
	priorState1Path  = validDir + "/prior-state-1.json"
)

func readFixture(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture %s: %v", path, err)
	}
	return data
}

func loadPublicKey(t *testing.T, path string) PublicKey {
	t.Helper()
	key, err := ParsePublicKey(readFixture(t, path))
	if err != nil {
		t.Fatalf("parse public key %s: %v", path, err)
	}
	return key
}

func loadTrustedKeys(t *testing.T) []PublicKey {
	t.Helper()
	return []PublicKey{loadPublicKey(t, trustedPubPath)}
}

func loadAllTestKeys(t *testing.T) []PublicKey {
	t.Helper()
	return []PublicKey{
		loadPublicKey(t, trustedPubPath),
		loadPublicKey(t, untrustedPubPath),
	}
}

// testKeypair generates an ephemeral Ed25519 keypair for in-test signing.
func testKeypair(t *testing.T) (ed25519.PrivateKey, PublicKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate test keypair: %v", err)
	}
	var keyID [8]byte
	if _, err := rand.Read(keyID[:]); err != nil {
		t.Fatalf("generate test key id: %v", err)
	}
	return priv, PublicKey{KeyID: keyID, Key: pub}
}

// signWithTestKey builds a detached Minisign signature file for message
// using an ephemeral in-test keypair (ED prehashed format by default;
// legacy selects the "Ed" direct format). It exists so tests can verify
// the pure-Go verifier against signatures it did not inherit from the
// 0B fixtures (no private key ships with the fixtures).
func signWithTestKey(t *testing.T, priv ed25519.PrivateKey, key PublicKey, message []byte, trustedComment string, legacy bool) []byte {
	t.Helper()
	alg := algEdPrehash
	if legacy {
		alg = algEdLegacy
	}
	var signed []byte
	if alg == algEdPrehash {
		digest := blake2b.Sum512(message)
		signed = ed25519.Sign(priv, digest[:])
	} else {
		signed = ed25519.Sign(priv, message)
	}
	block := make([]byte, 0, signatureBlockLen)
	block = append(block, alg...)
	block = append(block, key.KeyID[:]...)
	block = append(block, signed...)
	payload := make([]byte, 0, 64+len(trustedComment))
	payload = append(payload, signed...)
	payload = append(payload, trustedComment...)
	global := ed25519.Sign(priv, payload)
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "%stest signature\n", commentPrefix)
	buf.WriteString(base64.StdEncoding.EncodeToString(block))
	buf.WriteByte('\n')
	fmt.Fprintf(&buf, "%s%s\n", trustedCommentPrefix, trustedComment)
	buf.WriteString(base64.StdEncoding.EncodeToString(global))
	buf.WriteByte('\n')
	return buf.Bytes()
}

func TestParsePublicKeyValid(t *testing.T) {
	key := loadPublicKey(t, trustedPubPath)
	if len(key.Key) != 32 {
		t.Errorf("public key length = %d, want 32", len(key.Key))
	}
	// The comment line is UNTRUSTED text; the authoritative key id comes
	// from the base64 payload (3b5598f8c6d82dbc for the trusted fixture
	// key — it matches the signature block key id, which is what makes
	// the fixture signatures verify).
	if got := key.HexKeyID(); got != "3b5598f8c6d82dbc" {
		t.Errorf("HexKeyID = %q, want %q", got, "3b5598f8c6d82dbc")
	}
	untrusted := loadPublicKey(t, untrustedPubPath)
	if untrusted.KeyID == key.KeyID {
		t.Error("test keys share a key id")
	}
	if bytes.Equal(untrusted.Key, key.Key) {
		t.Error("test keys share a public key")
	}
}

func TestParsePublicKeyInvalid(t *testing.T) {
	cases := map[string][]byte{
		"empty":           {},
		"one line":        []byte("untrusted comment: minisign public key ABCDEF0123456789\n"),
		"three lines":     []byte("untrusted comment: x\nAAAA\nBBBB\n"),
		"missing prefix":  []byte("comment: x\nRWQ7VZj4xtgtvPl98ZqwNBa43RSXhXYQnUVf3FTtGEygl78yqnm/nDvN\n"),
		"empty comment":   []byte("untrusted comment:\nRWQ7VZj4xtgtvPl98ZqwNBa43RSXhXYQnUVf3FTtGEygl78yqnm/nDvN\n"),
		"bad base64":      []byte("untrusted comment: x\n!!!!not base64!!!!\n"),
		"wrong length":    []byte("untrusted comment: x\n" + base64.StdEncoding.EncodeToString(make([]byte, 41)) + "\n"),
		"wrong algorithm": []byte("untrusted comment: x\n" + base64.StdEncoding.EncodeToString(append([]byte("XX"), make([]byte, 40)...)) + "\n"),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParsePublicKey(data); !errors.Is(err, ErrMalformedPublicKey) {
				t.Errorf("ParsePublicKey error = %v, want ErrMalformedPublicKey", err)
			}
		})
	}
}

func TestParseSignatureValid(t *testing.T) {
	sigData := readFixture(t, snapshot1SigPath)
	sig, err := ParseSignature(sigData)
	if err != nil {
		t.Fatalf("ParseSignature: %v", err)
	}
	if string(sig.Alg[:]) != algEdPrehash {
		t.Errorf("Alg = %q, want %q", string(sig.Alg[:]), algEdPrehash)
	}
	trusted := loadPublicKey(t, trustedPubPath)
	if sig.KeyID != trusted.KeyID {
		t.Errorf("KeyID = %x, want %x", sig.KeyID, trusted.KeyID)
	}
	if sig.TrustedComment == "" {
		t.Error("TrustedComment is empty")
	}
}

func TestParseSignatureSizeBound(t *testing.T) {
	big := make([]byte, MaxSignatureBytes+1)
	for i := range big {
		big[i] = 'x'
	}
	if _, err := ParseSignature(big); !errors.Is(err, ErrSizeExceeded) {
		t.Errorf("ParseSignature oversize error = %v, want ErrSizeExceeded", err)
	}
}

func TestParseSignatureInvalid(t *testing.T) {
	valid := readFixture(t, snapshot1SigPath)
	lines := bytes.Split(bytes.TrimRight(valid, "\n"), []byte("\n"))
	cases := map[string][]byte{
		"three lines":     bytes.Join(lines[:3], []byte("\n")),
		"five lines":      append(append(append([]byte{}, valid...), lines[3]...), '\n'),
		"bad sig base64":  []byte("untrusted comment: x\n!!!!\ntrusted comment: y\nAAAA\n"),
		"short block":     []byte("untrusted comment: x\n" + base64.StdEncoding.EncodeToString(make([]byte, 73)) + "\ntrusted comment: y\n" + base64.StdEncoding.EncodeToString(make([]byte, 64)) + "\n"),
		"wrong algorithm": []byte("untrusted comment: x\n" + base64.StdEncoding.EncodeToString(append([]byte("XX"), make([]byte, 72)...)) + "\ntrusted comment: y\n" + base64.StdEncoding.EncodeToString(make([]byte, 64)) + "\n"),
		"missing prefix":  []byte("comment: x\n" + string(lines[1]) + "\ntrusted comment: y\n" + string(lines[3]) + "\n"),
		"empty trusted":   []byte("untrusted comment: x\n" + string(lines[1]) + "\ntrusted comment:\n" + string(lines[3]) + "\n"),
		"short global":    []byte("untrusted comment: x\n" + string(lines[1]) + "\ntrusted comment: y\n" + base64.StdEncoding.EncodeToString(make([]byte, 63)) + "\n"),
		"empty file":      {},
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseSignature(data); !errors.Is(err, ErrMalformedSignature) {
				t.Errorf("ParseSignature error = %v, want ErrMalformedSignature", err)
			}
		})
	}
}

func TestVerifyMinisignValid(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	verified, err := VerifyMinisign(loadTrustedKeys(t), message, sigData)
	if err != nil {
		t.Fatalf("VerifyMinisign: %v", err)
	}
	trusted := loadPublicKey(t, trustedPubPath)
	if verified.KeyID != trusted.KeyID {
		t.Errorf("verified key id = %s, want %s", verified.HexKeyID(), trusted.HexKeyID())
	}
}

func TestVerifyMinisignWrongKey(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	if _, err := VerifyMinisign([]PublicKey{loadPublicKey(t, untrustedPubPath)}, message, sigData); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign wrong-key error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignNoKeys(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	if _, err := VerifyMinisign(nil, message, sigData); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign no-keys error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignTamperedMessage(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	message[len(message)-2] ^= 0x01 // flip a byte in the raw JSON
	sigData := readFixture(t, snapshot1SigPath)
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, sigData); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign tampered-message error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignTamperedSignatureBlock(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	lines := bytes.Split(bytes.TrimRight(sigData, "\n"), []byte("\n"))
	block, err := base64.StdEncoding.DecodeString(string(lines[1]))
	if err != nil {
		t.Fatal(err)
	}
	block[20] ^= 0x01 // corrupt one signature byte
	lines[1] = []byte(base64.StdEncoding.EncodeToString(block))
	tampered := append(append([]byte{}, lines[0]...), '\n')
	tampered = append(tampered, append(lines[1], '\n')...)
	tampered = append(tampered, append(lines[2], '\n')...)
	tampered = append(tampered, lines[3]...)
	tampered = append(tampered, '\n')
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, tampered); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign tampered-block error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignTamperedGlobalSignature(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	lines := bytes.Split(bytes.TrimRight(sigData, "\n"), []byte("\n"))
	global, err := base64.StdEncoding.DecodeString(string(lines[3]))
	if err != nil {
		t.Fatal(err)
	}
	global[0] ^= 0x01
	lines[3] = []byte(base64.StdEncoding.EncodeToString(global))
	tampered := bytes.Join(lines, []byte("\n"))
	tampered = append(tampered, '\n')
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, tampered); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign tampered-global error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignTamperedTrustedComment(t *testing.T) {
	// Changing the trusted comment invalidates the global signature.
	message := readFixture(t, snapshot1Path)
	sigData := readFixture(t, snapshot1SigPath)
	lines := bytes.Split(bytes.TrimRight(sigData, "\n"), []byte("\n"))
	lines[2] = []byte(trustedCommentPrefix + "tampered comment")
	tampered := bytes.Join(lines, []byte("\n"))
	tampered = append(tampered, '\n')
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, tampered); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign tampered-comment error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignMessageTooLarge(t *testing.T) {
	message := make([]byte, MaxSnapshotBytes+1)
	sigData := readFixture(t, snapshot1SigPath)
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, sigData); !errors.Is(err, ErrSizeExceeded) {
		t.Errorf("VerifyMinisign oversize-message error = %v, want ErrSizeExceeded", err)
	}
}

func TestVerifyMinisignSignatureTooLarge(t *testing.T) {
	message := readFixture(t, snapshot1Path)
	bigSig := make([]byte, MaxSignatureBytes+1)
	if _, err := VerifyMinisign(loadTrustedKeys(t), message, bigSig); !errors.Is(err, ErrSizeExceeded) {
		t.Errorf("VerifyMinisign oversize-signature error = %v, want ErrSizeExceeded", err)
	}
}

func TestVerifyMinisignRoundTripPrehashed(t *testing.T) {
	priv, key := testKeypair(t)
	message := []byte(`{"schema": 1, "roundtrip": true}`)
	sigData := signWithTestKey(t, priv, key, message, "timestamp:123\tfile:test\thashed", false)
	verified, err := VerifyMinisign([]PublicKey{key}, message, sigData)
	if err != nil {
		t.Fatalf("VerifyMinisign prehashed round trip: %v", err)
	}
	if verified.KeyID != key.KeyID {
		t.Errorf("verified key id = %s, want %s", verified.HexKeyID(), hex.EncodeToString(key.KeyID[:]))
	}
	// A different key must not verify.
	_, other := testKeypair(t)
	if _, err := VerifyMinisign([]PublicKey{other}, message, sigData); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign other-key error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignRoundTripLegacyEd(t *testing.T) {
	// The legacy "Ed" (direct, non-prehashed) format must verify too.
	priv, key := testKeypair(t)
	message := readFixture(t, snapshot1Path)
	sigData := signWithTestKey(t, priv, key, message, "timestamp:123\tfile:legacy", true)
	if _, err := VerifyMinisign([]PublicKey{key}, message, sigData); err != nil {
		t.Fatalf("VerifyMinisign legacy round trip: %v", err)
	}
	// Sanity: flipping the algorithm marker to the prehashed branch must
	// NOT verify a signature made over the raw bytes (the global comment
	// signature still covers the unchanged 64-byte sig, so only the
	// algorithm-dependent block verification can fail).
	lines := bytes.Split(bytes.TrimRight(sigData, "\n"), []byte("\n"))
	block, err := base64.StdEncoding.DecodeString(string(lines[1]))
	if err != nil {
		t.Fatal(err)
	}
	block[0], block[1] = algEdPrehash[0], algEdPrehash[1]
	lines[1] = []byte(base64.StdEncoding.EncodeToString(block))
	tampered := bytes.Join(lines, []byte("\n"))
	tampered = append(tampered, '\n')
	if _, err := VerifyMinisign([]PublicKey{key}, message, tampered); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign algorithm-swap error = %v, want ErrSignatureInvalid", err)
	}
}

func TestVerifyMinisignOverlappingRotation(t *testing.T) {
	// Overlapping key rotation (registry-schema.md §10): two trusted keys,
	// signature made with the second one — any single key authorizes.
	privA, keyA := testKeypair(t)
	privB, keyB := testKeypair(t)
	_ = privA
	message := []byte("rotation test message")
	sigData := signWithTestKey(t, privB, keyB, message, "timestamp:1\tfile:rotation", false)
	if _, err := VerifyMinisign([]PublicKey{keyA, keyB}, message, sigData); err != nil {
		t.Fatalf("VerifyMinisign overlapping rotation: %v", err)
	}
	if _, err := VerifyMinisign([]PublicKey{keyA}, message, sigData); !errors.Is(err, ErrSignatureInvalid) {
		t.Errorf("VerifyMinisign single-wrong-key error = %v, want ErrSignatureInvalid", err)
	}
}

// ensure the unused-import guard stays honest if imports shift.
