// Package llmmanager is the module-root package of llm-manager. It exists
// solely to carry the EMBEDDED RECIPE CATALOG: the Recipe Schema v1 files
// under recipes/ are embedded into every llmmgr build via //go:embed, so
// the single static llmmgr binary is a self-contained recipe catalog —
// `llmmgr engine recipes` and the short-name
// `llmmgr engine install-prebuilt <name>/<variant>` work from ANY working
// directory on ANY Linux host with ZERO repository checkout.
//
// The embedded FS is the SINGLE SOURCE OF TRUTH for the shipped recipes:
// there are no duplicated recipe files anywhere else in the repository —
// recipes/<engine>/*.toml is both the on-disk contract (validator,
// scripts/build-engine.sh) and the embedded catalog.
//
// The pattern recipes/*/*.toml matches exactly the variant recipes and
// their sibling source.toml files (recipes/<dir>/<variant>.toml):
// recipes/schema/ carries no .toml files, so the schema tooling is never
// embedded, and hidden/underscore files are excluded by Go's embed rules.
package llmmanager

import "embed"

// EmbeddedRecipes is the read-only FS carrying the shipped Recipe Schema
// v1 catalog: every recipes/<dir>/*.toml file (variant recipes plus the
// sibling source.toml of each family). Consumers walk it with
// installer.DiscoverRecipes(EmbeddedRecipes, "recipes").
//
//go:embed recipes/*/*.toml
var EmbeddedRecipes embed.FS
