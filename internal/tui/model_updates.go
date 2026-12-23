package tui

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

func updateRef(set store.ModelSet, rev string) string {
	quant := aliases.NormalizeQuant(set.Quant)
	if set.Format == aliases.FormatSafetensors {
		quant = ""
	}
	return (aliases.Ref{Org: set.Org, Repo: set.Repo, Quant: quant, Rev: rev}).String()
}

func setProjector(set store.ModelSet) string {
	for _, member := range set.Members {
		if member.Role == aliases.RoleMMProj {
			return member.RelativePath
		}
	}
	return ""
}

// Resolve catalog IDs before the second version exists. An unversioned
// query can become ambiguous as soon as the new set is published.
func (s *Service) modelUpdateCatalog(ctx context.Context) (map[string][]store.DownloadableModel, error) {
	doc, err := s.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return nil, err
	}
	models, err := s.ModelManager()
	if err != nil {
		return nil, err
	}
	linked := make(map[string][]store.DownloadableModel)
	for _, entry := range doc.Models {
		query := CatalogModelRef(entry)
		ref, err := aliases.ParseRef(query)
		if err != nil || (ref.Rev != aliases.DefaultRev && !aliases.IsCommitSHA(ref.Rev)) {
			continue // keep digest, import, tag and other branch pins intact
		}
		set, err := models.Lookup(ctx, query)
		if errors.Is(err, modelstore.ErrModelNotFound) || errors.Is(err, modelstore.ErrAmbiguousModel) {
			continue
		}
		if err != nil {
			return nil, err
		}
		linked[set.SetDigest] = append(linked[set.SetDigest], entry)
	}
	return linked, nil
}

func (m *Model) showModelUpdates(reports []ModelUpdateReport) tea.Cmd {
	view := newViewerModal("Model updates", formatModelUpdateReports(reports), m.width, m.height)
	var choices []paletteAction
	for _, r := range reports {
		if !r.Newer {
			continue
		}
		label := r.DisplayID
		if r.MMProj != "" {
			label += " · " + r.MMProj
		}
		choices = append(choices, paletteAction{
			Title: label, Hint: "→ " + r.RemoteRev,
			Run: func(m *Model) tea.Cmd { return m.confirmModelUpdate(r) },
		})
	}
	if len(choices) > 0 {
		view.onPull = func(m *Model) tea.Cmd {
			if len(choices) == 1 {
				return choices[0].Run(m)
			}
			picker := newPickerModal("Choose a model to update", choices)
			picker.onCancel = func(m *Model) tea.Cmd { return m.openModal(view) }
			return m.openModal(picker)
		}
	}
	m.setStatus("checked %d model sets · %d updates available", len(reports), len(choices))
	return m.openModal(view)
}

// A resumed update must use the staged revision even if main moved again.
// Re-read the catalog so the confirmation reflects edits since the stop.
func (m *Model) resumeModelUpdate(row downloadRow) tea.Cmd {
	svc := m.svc
	return m.startJob("check update targets", func(ctx context.Context, _ jobEmitter) (any, error) {
		models, err := svc.ModelManager()
		if err != nil {
			return nil, err
		}
		old, err := models.Lookup(ctx, store.RefPrefixSetDigest+row.Partials[0].UpdateFrom)
		if errors.Is(err, modelstore.ErrModelNotFound) {
			return nil, nil
		}
		if err != nil {
			return nil, err
		}
		ref, err := aliases.ParseRef(row.Ref)
		if err != nil || !aliases.IsCommitSHA(ref.Rev) || updateRef(old, ref.Rev) != row.Ref {
			return nil, errors.New("saved update does not match the partial download")
		}
		linked, err := svc.modelUpdateCatalog(ctx)
		if err != nil {
			return nil, err
		}
		return ModelUpdateReport{
			Org: old.Org, Repo: old.Repo, LocalSet: old, LocalRev: shortRev(old.Revision),
			PullRef: row.Ref, RemoteRev: shortRev(ref.Rev), MMProj: row.MMProj, Catalog: linked[old.SetDigest],
		}, nil
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			return nil
		}
		if value == nil {
			return m.pullForm(row.Ref, nil, row.MMProj)
		}
		return m.confirmModelUpdate(value.(ModelUpdateReport))
	})
}

func (m *Model) confirmModelUpdate(r ModelUpdateReport) tea.Cmd {
	var b strings.Builder
	fmt.Fprintf(&b, "Pull %s?\nCurrent revision: %s (kept on disk)\n", r.PullRef, r.LocalRev)
	if r.MMProj != "" {
		fmt.Fprintf(&b, "Vision projector: %s\n", r.MMProj)
	}
	if len(r.Catalog) > 0 {
		var ids []string
		for _, entry := range r.Catalog {
			ids = append(ids, entry.ID)
		}
		sort.Strings(ids)
		fmt.Fprintf(&b, "\nAfter verification, switch these catalog entries to %s:\n%s", r.RemoteRev, strings.Join(ids, "\n"))
	}
	return m.openModal(&confirmModal{
		title: "Pull model update", body: b.String(),
		onConfirm: func(m *Model) tea.Cmd {
			return m.startPullJob(r.PullRef, PullOpts{IncludeVision: r.MMProj != "", MMProj: r.MMProj, update: &r})
		},
	})
}

func (m *Model) finishModelUpdate(r ModelUpdateReport, set store.ModelSet) tea.Cmd {
	if set.SetDigest == r.LocalSet.SetDigest {
		m.setStatus("model files are unchanged · kept existing catalog entries")
		return tea.Batch(m.refreshModels(), m.refreshDownloads())
	}
	svc := m.svc
	return m.startJob("update model catalog", func(ctx context.Context, _ jobEmitter) (any, error) {
		return nil, svc.applyModelUpdate(ctx, r, set)
	}, func(_ any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("Model downloaded, catalog unchanged: %v", err)
		} else {
			m.setStatus("updated %s and %d catalog entries", ModelDisplayID(set), len(r.Catalog))
		}
		return tea.Batch(m.refreshModels(), m.refreshDownloads(), m.refreshCatalogAndRouter())
	})
}

func (s *Service) applyModelUpdate(ctx context.Context, r ModelUpdateReport, set store.ModelSet) error {
	if updateRef(set, set.Revision) != r.PullRef || set.Format != r.LocalSet.Format {
		return errors.New("downloaded set differs from the selected update")
	}
	models, err := s.ModelManager()
	if err != nil {
		return err
	}
	// Two different projector choices can share a Hub ref. Only publish a
	// query that resolves to the set we just verified.
	target := r.PullRef
	got, err := models.Lookup(ctx, target)
	if errors.Is(err, modelstore.ErrAmbiguousModel) || (err == nil && got.SetDigest != set.SetDigest) {
		target = store.RefPrefixSetDigest + set.SetDigest
	} else if err != nil {
		return err
	}
	var oldPath, newPath string
	if r.MMProj != "" {
		if setProjector(set) == "" {
			return errors.New("updated model is missing its vision projector")
		}
		paths := s.effPaths()
		oldDir, err := paths.ModelDir(r.Org, r.Repo, r.LocalSet.Revision)
		if err != nil {
			return err
		}
		newDir, err := paths.ModelDir(set.Org, set.Repo, set.Revision)
		if err != nil {
			return err
		}
		oldPath = filepath.Join(oldDir, setProjector(r.LocalSet))
		newPath = filepath.Join(newDir, setProjector(set))
	}
	return s.Stores().DownloadableModels().Update(ctx, func(doc *store.DownloadableModelsDoc) error {
		for _, original := range r.Catalog {
			entry := doc.Models[original.ID]
			if !reflect.DeepEqual(entry, original) {
				return fmt.Errorf("%s changed during download, check updates again", original.ID)
			}
			entry.HFRef, entry.Revision = target, ""
			// Keep custom projectors. Only move an explicit override pointing
			// to the exact projector that belonged to the old set.
			if oldPath != "" {
				opts, err := profiles.FromMap(entry.RuntimeOptions)
				if err != nil {
					return err
				}
				for i, arg := range opts.ExtraArgs {
					switch {
					case arg == "--mmproj="+oldPath:
						opts.ExtraArgs[i] = "--mmproj=" + newPath
					case arg == oldPath && i > 0 && opts.ExtraArgs[i-1] == "--mmproj":
						opts.ExtraArgs[i] = newPath
					default:
						continue
					}
					entry.RuntimeOptions[profiles.KeyExtraArgs] = opts.ExtraArgs
					entry.RuntimeOptions[profiles.FingerprintKey] = profiles.Fingerprint(opts)
				}
			}
			entry.UpdatedAt = nowRFC3339()
			doc.Models[entry.ID] = entry
		}
		return nil
	})
}
