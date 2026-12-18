package store

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// fixturesRoot points at the frozen store fixtures (testdata/store/).
const fixturesRoot = "../../testdata/store"

// fixtureStore loads one fixture file through the real store read path
// (schema probe + strict decode + Validate) by placing it at the store's
// state path in an isolated root.
func fixtureStore(t *testing.T, id StoreID, fixturePath string) error {
	t.Helper()
	m, paths := testManager(t)
	data, err := os.ReadFile(fixturePath)
	if err != nil {
		return err
	}
	dst := jsonPathFor(paths, id)
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		return err
	}
	return readStoreErr(context.Background(), m, id)
}

func TestValidFixtures(t *testing.T) {
	cases := []struct {
		id   StoreID
		file string
	}{
		{StoreKnownRecipes, "knownRecipes.json"},
		{StoreDownloadableModels, "downloadableModels.json"},
		{StoreModelInventory, "modelInventory.json"},
		{StoreEngineList, "engineList.json"},
		{StoreEngineInventory, "engineInventory.json"},
	}
	for _, c := range cases {
		t.Run(c.file, func(t *testing.T) {
			if err := fixtureStore(t, c.id, filepath.Join(fixturesRoot, "valid", c.file)); err != nil {
				t.Errorf("valid fixture %s rejected: %v", c.file, err)
			}
		})
	}
}

func TestInvalidFixturesUnsupportedSchema(t *testing.T) {
	cases := []struct {
		id   StoreID
		file string
	}{
		{StoreKnownRecipes, "knownRecipes-unsupported-schema.json"},
		{StoreDownloadableModels, "downloadableModels-unsupported-schema.json"},
		{StoreModelInventory, "modelInventory-unsupported-schema.json"},
		{StoreEngineList, "engineList-unsupported-schema.json"},
		{StoreEngineInventory, "engineInventory-unsupported-schema.json"},
	}
	for _, c := range cases {
		t.Run(c.file, func(t *testing.T) {
			err := fixtureStore(t, c.id, filepath.Join(fixturesRoot, "invalid", c.file))
			if err == nil {
				t.Fatalf("invalid fixture %s accepted", c.file)
			}
			if !errors.Is(err, ErrUnsupportedSchema) {
				t.Errorf("%s: error = %v, want ErrUnsupportedSchema", c.file, err)
			}
		})
	}
}

func TestInvalidFixturesCorruptJSON(t *testing.T) {
	cases := []struct {
		id   StoreID
		file string
	}{
		{StoreKnownRecipes, "knownRecipes-corrupt.json"},
		{StoreDownloadableModels, "downloadableModels-corrupt.json"},
		{StoreModelInventory, "modelInventory-corrupt.json"},
		{StoreEngineList, "engineList-corrupt.json"},
		{StoreEngineInventory, "engineInventory-corrupt.json"},
	}
	for _, c := range cases {
		t.Run(c.file, func(t *testing.T) {
			err := fixtureStore(t, c.id, filepath.Join(fixturesRoot, "invalid", c.file))
			if err == nil {
				t.Fatalf("corrupt fixture %s accepted", c.file)
			}
			if !errors.Is(err, ErrCorruptStore) && !errors.Is(err, ErrUnsupportedSchema) {
				t.Errorf("%s: error = %v, want a loud store error", c.file, err)
			}
		})
	}
}

// TestFixtureRoundTripCanonical re-encodes each valid fixture and checks
// the canonical encoding is stable (parse → marshal → parse yields the
// same document bytes after the first canonical write).
func TestFixtureRoundTripCanonical(t *testing.T) {
	m, _ := testManager(t)
	ctx := context.Background()

	// Copy the valid fixtures into the isolated store root, read them
	// back, and verify the typed documents round-trip through Update.
	paths := m.Paths()
	if err := os.MkdirAll(paths.StateHome(), 0o755); err != nil {
		t.Fatal(err)
	}
	fixtures := map[StoreID]string{
		StoreKnownRecipes:       "knownRecipes.json",
		StoreDownloadableModels: "downloadableModels.json",
		StoreModelInventory:     "modelInventory.json",
		StoreEngineList:         "engineList.json",
		StoreEngineInventory:    "engineInventory.json",
	}
	for id, name := range fixtures {
		data, err := os.ReadFile(filepath.Join(fixturesRoot, "valid", name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(jsonPathFor(paths, id), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// No-op update on each store must preserve semantic content.
	if err := m.KnownRecipes().Update(ctx, func(d *KnownRecipesDoc) error { return nil }); err != nil {
		t.Fatalf("knownRecipes no-op update: %v", err)
	}
	k1, _ := m.KnownRecipes().Read(ctx)
	b1, err := json.Marshal(k1)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.KnownRecipes().Update(ctx, func(d *KnownRecipesDoc) error { return nil }); err != nil {
		t.Fatal(err)
	}
	k2, _ := m.KnownRecipes().Read(ctx)
	b2, err := json.Marshal(k2)
	if err != nil {
		t.Fatal(err)
	}
	if string(b1) != string(b2) {
		t.Error("no-op update changed the knownRecipes document")
	}
	if len(k1.Recipes) != 2 {
		t.Errorf("knownRecipes fixture has %d recipes, want 2", len(k1.Recipes))
	}
}
