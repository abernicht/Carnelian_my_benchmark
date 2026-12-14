# Carnelian versioning

Carnelian uses Calendar Versioning (`YYYY.MM.N`) for fork releases starting at `2026.12.1`, while keeping upstream Strata's internal build and product numbers intact for compatibility.

## Format

Each Carnelian release version has the shape `YYYY.MM.N`:

- `YYYY` is the four-digit release year (for example `2026`).
- `MM` is the two-digit zero-padded release month (`01` through `12`).
- `N` is a 1-based release counter within that month (`1`, `2`, `3`, and so on).

Git release tags add a `v` prefix (`v2026.12.1`). Upstream Strata tags (`v0.1.0` through `v0.1.43.1`) stay untouched in git history and do not collide with `vYYYY.MM.*` tags.

## Upstream Strata versions

Carnelian preserves upstream Strata's own version constants unchanged:

- `STRATA_VERSION` (`0.1.77` in `engine/CMakeLists.txt`) identifies the engine build version checked by `tools/`, `strata_control`, and `session is up` logs.
- `PRODUCT_VERSION` (`0.2.29` in `terminal/strata_cli/__init__.py`) identifies the Strata compatibility base used by feature gates (`APP_FEATURE_MIN` and `ENGINE_FEATURE_MIN`).

Keeping these upstream values unchanged prevents merge conflicts during upstream syncs and keeps existing version parsers working.

## Where the version lives

The single source of truth is the root file `CARNELIAN_VERSION`. Every runtime component reads from it:

- `engine/CMakeLists.txt` reads `CARNELIAN_VERSION` at configure time (tracked via `CMAKE_CONFIGURE_DEPENDS`) and defines `CARNELIAN_VERSION`. If the file is missing, CMake falls back to `"dev"`.
- `engine/src/program/generate.cpp` includes the Carnelian version in `strata --version` (`strata 0.1.77 (carnelian 2026.12.1)`) and in the startup line (`strata generate: session is up (engine 0.1.77, carnelian 2026.12.1)`).
- `terminal/strata_cli/__init__.py` exposes `carnelian_version()`, and `terminal/strata.py --version` prints it alongside the upstream Strata product and build versions (`strata 0.2.29 (build 0.1.77; carnelian 2026.12.1; ...)`).
- `terminal/serve/server.py` exposes `"carnelian_version"` in `GET /health` and `GET /api/health` responses.

## When to bump

Increment `N` on `rx7900xtx` when cutting a new Carnelian release after an upstream Strata sync, a measured RX 7900 XTX performance milestone, or a batch of fixes. When the calendar month changes, update `YYYY.MM` and reset `N` to `1`.

Branches under `experimental/` (such as `experimental/windows-7900xtx`) are experimental ports and do not receive `vYYYY.MM.N` release tags.

## Cutting a release

1. Update `CARNELIAN_VERSION` to the new `YYYY.MM.N` value.
2. Update the version mention in [README.md](../README.md) if the release introduces user-facing changes.
3. Run the verification checks in [CONTRIBUTING.md](../.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge), including an RX 7900 XTX (`gfx1100`) engine build and smoke run when engine code changed.
4. Commit on `rx7900xtx`, create an annotated tag (`git tag -a vYYYY.MM.N -m "Carnelian vYYYY.MM.N"`), and push both the branch and the tag.
