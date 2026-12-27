package router

import "context"

// VerifyPending resolves cold entries one at a time and publishes each
// completed result in an immutable catalog snapshot. Run it after initial
// setup or a successful reload. beforePublish runs under verifyMu to pin any
// external adapter before its workload becomes visible; afterPublish runs
// once the updated snapshot has been published. Neither callback runs on a
// request.
func (rt *Router) VerifyPending(resolve func(context.Context, string) CatalogEntry, beforePublish func(CatalogEntry), afterPublish ...func(CatalogEntry)) {
	rt.verifyMu.Lock()
	defer rt.verifyMu.Unlock()
	snapshot := rt.catalog.snap.Load()
	if rt.shutdown.Err() != nil || snapshot == nil || snapshot.verifyingCount == 0 {
		return
	}
	if rt.cancelVerification != nil {
		rt.cancelVerification()
	}
	ctx, cancel := context.WithCancel(rt.shutdown)
	previous := rt.verificationDone
	done := make(chan struct{})
	rt.cancelVerification, rt.verificationDone = cancel, done

	go func() {
		defer close(done)
		defer cancel()
		if previous != nil {
			<-previous
		}
		for i := range snapshot.ordered {
			if ctx.Err() != nil {
				return
			}
			pending := &snapshot.ordered[i].entry
			if !pending.Verifying {
				continue
			}
			// Hash without holding the reload lock. A successful reload
			// cancels this generation even if the same ID was re-used.
			entry := resolve(ctx, pending.PublicID)
			rt.verifyMu.Lock()
			if ctx.Err() != nil {
				rt.verifyMu.Unlock()
				return
			}
			if entry.PublicID != pending.PublicID || entry.Workload.ID == "" || entry.Verifying {
				entry = *pending
				entry.Verifying = false
				entry.ProvisionError = "invalid catalog verification result"
			}
			if beforePublish != nil {
				beforePublish(entry)
			}
			snapshot = rt.catalog.completeVerification(snapshot, i, entry)
			rt.verifyMu.Unlock()
			if snapshot == nil {
				return
			}
			rt.sched.notifyChange()
			for _, fn := range afterPublish {
				if fn != nil {
					fn(entry)
				}
			}
		}
	}()
}
