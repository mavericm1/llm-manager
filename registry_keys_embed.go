package llmmanager

import "embed"

// EmbeddedRegistryKeys is the read-only FS carrying the trusted Minisign
// Ed25519 public key files under registry/keys/ (for example
// registry/keys/release-trusted.pub plus any overlapping rotation keys).
//
// Embedding the directory (rather than a *.pub glob) allows the binary to
// build cleanly before the owner provisions the first production key while
// failing closed (zero embedded keys) until a .pub file is committed. Every
// *.pub file placed in registry/keys/ is automatically embedded into llmmgr.
//
//go:embed registry/keys
var EmbeddedRegistryKeys embed.FS
