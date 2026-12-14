# Research decisions

- **Provenance.** The three source reviews found untracked specifications with differing base commits. Compare the [existing hashes](sources.md) and task states against registered branches. A commit-only lookup would omit the reviewed files. Copying the trees would create competing ledgers.
- **Verification.** The [source reviews](workstreams.md) found unchecked work with passing tests and checked work with open prerequisites. Preserve both dimensions. Reconstructing task state from file existence would erase that distinction.
- **Isolation.** Use synthetic failures and fixtures per source. A shared live run would mix photo safety, billing, model identity and migration permissions. Retain the [independent review](architecture.md) and defer any material change to a separate decision.
