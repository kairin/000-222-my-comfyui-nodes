# Local source check

Run the command in [quickstart](../quickstart.md) from the master checkout. It reads sources.md and local Git worktree registrations. Compare branch base, feature selector, managed context, indexed file contents and checked/open IDs. Each source produces a separate outcome. Missing branches are unavailable. Drift or malformed records fail the check without revealing source text or absolute paths. Exit zero only for three matches. Never write to a checkout or contact a service. Additional artifacts outside the snapshot are outside this check.
