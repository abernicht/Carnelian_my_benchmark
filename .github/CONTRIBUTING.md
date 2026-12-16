# Contributing to Carnelian

AI assistance is welcome here. Every contributor is responsible for understanding each changed line and supplying real verification evidence.

These guidelines apply to issues, pull requests, benchmark reports, and any agents helping prepare them. You should be able to explain your diff and answer review questions directly.

## Carnelian or upstream Strata

Carnelian is a fork of [Strata](https://github.com/Niko1221/Strata) focused on AMD Radeon RX 7900 XTX (`gfx1100`) inference on Linux and ROCm.

- Send RX 7900 XTX (`gfx1100`) tuning, ROCm/HIP fixes, EXL3 expert changes, and 7900 XTX benchmarks to [Carnelian](https://github.com/android-imdad/Carnelian) against the `rx7900xtx` branch.
- Send general NVIDIA CUDA, Apple Metal, Intel SYCL, desktop app, or platform-wide Strata changes upstream to [Niko1221/Strata](https://github.com/Niko1221/Strata).
- Experimental ports such as `experimental/windows-7900xtx` live on `experimental/*` branches. Keep `rx7900xtx` focused on changes validated on the Linux ROCm target or clean Python/tooling fixes.

## Before you start

1. Search open and closed [issues](https://github.com/android-imdad/Carnelian/issues) and [pull requests](https://github.com/android-imdad/Carnelian/pulls) first. Add new measurements or reproductions to an existing thread if one already covers your case.
2. Read [AGENTS.md](../AGENTS.md), [docs/RX7900XTX.md](../docs/RX7900XTX.md), [docs/AGENT_SETUP.md](../docs/AGENT_SETUP.md), and [docs/VERSIONING.md](../docs/VERSIONING.md) for context on the branch layout, hardware defaults, and versioning rules.
3. Open an issue to agree on scope before starting large features, refactors, or changes to default behavior. Focused bug fixes, targeted kernel patches, and benchmark reports can go straight to a PR targeting `rx7900xtx`.
4. Keep one problem per PR. Update the existing PR after review comments instead of opening a duplicate PR for the same change.

Do not resubmit a declined proposal under a new title. If new measurements or facts change the trade-off, post them in the original thread so a maintainer can decide whether to reopen it.

## Reporting bugs

Use the [issue forms](https://github.com/android-imdad/Carnelian/issues/new/choose). Include:

- The smallest command or config that reproduces the bug, along with expected and actual output.
- Your commit SHA or `CARNELIAN_VERSION`, `strata --version` output, OS, ROCm version, GPU and VRAM, and model/quantization details.
- Exact error messages and relevant logs, with API keys, hostnames, and personal paths removed.
- Reproduction status: label findings based solely on reading code or running static checks as `unconfirmed static analysis`, and explain the path you traced and how to test it.

Never invent reproduction steps, hardware readings, or logs. Feature requests should describe the user need and any current workaround; questions should say what you already tried.

```text
Problem: <observed behavior>
Environment: <commit or CARNELIAN_VERSION, OS, ROCm version, GPU/VRAM, model/quant, relevant settings>
Reproduce: <exact command or short sequence>
Expected: <intended behavior>
Actual: <observed behavior and exact error>
Evidence: <sanitized log excerpt>
Reproduction status: <reproduced locally OR unconfirmed static analysis>
```

## Titles and pull requests

Prefix your PR or issue title with its area, such as `[Engine]`, `[Benchmark]`, `[Docs]`, `[TUI]`, `[GUI]`, or `[Other]`, or use a clear conventional prefix like `fix(drafting):` or `perf(gfx11):`. Lead the PR description with the problem and the measured or observed result, followed by why the fix is needed, compatibility effects, and any limits.

- Keep unrelated formatting, dependency bumps, and cleanup out of your diff.
- New engine switches must be opt-in so the default path stays unchanged unless you have same-machine RX 7900 XTX measurements showing a clear win and passing quality checks.
- Update documentation when your change alters user-facing flags, defaults, or setup steps.
- Inspect the complete diff before submitting and strip debug output, credentials, and private filesystem paths.
- Add a focused regression test where practical. Docs-only changes need link checks and do not require GPU builds.

## Run the whole check before you merge

`python tools/check` runs the upstream check suite (one step per area, reporting passed, failed, skipped, and not run). Run every step your environment supports, especially when touching shared Python tables, defaults, or docs:

| Step | What it runs |
|---|---|
| `py-tests` | `pytest terminal/tests` (excluding `snapshot`) |
| `py-serve` | `pytest terminal/serve` |
| `py-tools` | `pytest terminal/tools/test_*.py tools/test_*.py` |
| `host-typecheck`, `host-test`, `host-build` | `npm run typecheck`, `npm test`, `npm run build` in `app/host` |
| `cmake-cpu` | CMake `cpu-check` preset configure, build, and CTest |
| `cmake-metal`, `cuda-compile`, `hip-compile` | Engine compile/link checks for Metal (macOS), CUDA, and AMD HIP (marked "not run" where the toolkit is missing) |
| `snapshot`, `docs` | Config snapshot (Node 24+) and documentation/manifest checks |

Do not rely only on the test file next to your edit, because changes to defaults or model tables affect tests across `terminal/tests`, `terminal/serve`, and `app/host`. Never delete or skip a failing test to make a run pass. If you touch C++ or HIP engine files, rebuild every affected target (`build-q4-hip` for Qwen4 `q4_lite` and `build-hip` for Flash-Next 125B) before requesting review.

## Validation and evidence

List exact commands, the commit and hardware tested, and observed output. Keep passed, failed, and not run checks in separate lists.

- Compile checks and Python mocks do not verify GPU execution. If you cannot build or run on an RX 7900 XTX (for example, when editing from another OS or GPU), mark the PR as draft, list what was not run, and ask for targeted hardware testing.
- Performance changes require paired before/after runs on the same machine and workload with every modified environment variable and flag documented, plus perplexity/KLD/top-1 parity checks when math or kernel selection changes. Keep outliers, failures, and variance visible.

```text
Problem and result: <trigger and behavior before/after>
Related discussion: <issue URL if applicable>
Approach: <why this change and compatibility impact>
Validation:
  Passed: <exact command, environment, observed output>
  Failed: <exact command and failure, or none>
  Not run: <check, reason, and what remains unverified>
Limits: <known limitations or follow-up work>
```

## AI-assisted contributions

Use coding agents to investigate, draft, and test changes you review yourself. Verify every claim against the source files and actual command output before posting.

Never submit fabricated benchmarks, invented logs, or unverified claims. Do not open batches of speculative issues or PRs generated by scanning the repository; consolidate verified findings into a single clear report or focused fix.

## Sharing a benchmark

Benchmark-only PRs should add a dated folder under `docs/bench-results/` containing a human-readable `README.md`, raw `results.json` output from `terminal/tools/strata_bench.py`, sanitized commands/configs, and supporting logs. Include failed requests and slow runs, and follow [docs/COMMUNITY_BENCHMARKS.md](../docs/COMMUNITY_BENCHMARKS.md) and [docs/BENCHMARK_PROTOCOL.md](../docs/BENCHMARK_PROTOCOL.md).
