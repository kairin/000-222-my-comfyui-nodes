# Offline validation for contributors

Use the master checkout with uv and Git. For a full comparison register all three original worktrees listed in [sources.md](sources.md) with their untracked material intact.

1. Run `uv run --no-project --with pytest python -m pytest -q tests/test_platform_sources.py`. Synthetic controls must detect altered files, task states, pointers and missing sources without a real checkout dependency.
2. Run `uv run --no-project python scripts/check_platform_sources.py`. Expect 008, 009 and 010 to match with 49, 90 and 34 tasks respectively. Investigate any changed source against the dated inventory before reusing evidence. Do not reset the worktree.
3. Follow [workstream gates](workstreams.md) and compare with [current observations](checks.md). Keep offline evidence separate from photo, provider, deployment and cloud acceptance.
