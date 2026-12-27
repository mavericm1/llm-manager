package store

import (
	"context"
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
