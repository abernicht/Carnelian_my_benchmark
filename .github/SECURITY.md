# Security

## Reporting a vulnerability

Report security vulnerabilities privately through GitHub private vulnerability reporting on [android-imdad/Carnelian](https://github.com/android-imdad/Carnelian/security/advisories/new) (Security tab, Report a vulnerability). Include reproduction steps, the request or configuration involved, your Carnelian version (`CARNELIAN_VERSION` or commit SHA), `strata --version` output, and the security impact.

If the issue originates in inherited [upstream Strata](https://github.com/Niko1221/Strata) code (for example the desktop app, packaging feed, or non-HIP backends), report it to [upstream Strata advisories](https://github.com/Niko1221/Strata/security/advisories/new) as well so both repositories can coordinate fixes.

Public hardening suggestions and non-sensitive bugs belong in [Carnelian issues](https://github.com/android-imdad/Carnelian/issues) or a pull request.

## Supported versions

Security fixes target the current `rx7900xtx` branch head (the latest `CARNELIAN_VERSION` release). Older snapshots and branches under `experimental/` (such as `experimental/windows-7900xtx`) do not receive security backports.

## What the server exposes

Carnelian serves models locally over HTTP via `terminal/serve/server.py`. By default it binds to localhost only. Full option descriptions live in [docs/DETAILS.md](../docs/DETAILS.md).

- Bind address: `127.0.0.1` by default. Passing `--host 0.0.0.0` or setting `"host"` in your run config opens the server to the local network and prints a warning when no API key is configured.
- API key: `"api_key"` in the run config or `STRATA_API_KEY` in the environment enforces constant-time bearer authentication on `/v1/*`, every `POST` route, and state/telemetry endpoints (`/status`, `/metrics`, `/metrics/prometheus`, `/settings`, `/mcp`, `/props`, `/slots`, `/api/requests`, `/config`). Always configure an API key (for example in `~/.config/strata/api_key` with `0600` permissions) before exposing the server beyond `127.0.0.1`.
- Host header check (DNS rebinding protection): when no API key is set, the server rejects requests whose `Host` header is outside known local names (`localhost`, loopback IPs, bind address, or host name when listening beyond localhost) with HTTP 403. `"allowed_hosts"` adds explicit hostnames.
- Origin check and CORS: without an API key, browser `POST` requests carrying an `Origin` header from external sites receive HTTP 403 unless listed in `"trusted_origins"` or `"cors_origins"`. Control and tool endpoints (`/settings`, `/config`, `/load`, `/unload`, `/mcp`) require JSON requests from Carnelian's own origin or `"trusted_origins"`, and `/config` blocks updates to network, key, MCP, and binary path keys. CORS stays off unless `"cors_origins"` is configured, and applies to `/v1/*` only.
- MCP tools: disabled unless you configure `"mcp_servers"` (or `--mcp-config`) and request them. Configured MCP servers run with your OS user permissions and are invoked when the model emits tool calls.
- Request monitor and prompt reuse: `/api-monitor` (which stores recent prompts and responses in memory) is disabled unless `"api_monitor": true` is set. Independent of `/api-monitor`, the server keeps recent prompt token/text state in process memory for prefix cache reuse and discards it on exit.

## Source builds and local files

Carnelian is built directly from source (`cmake`, `ninja`, `hipcc`) on Linux and ROCm (`docs/AGENT_SETUP.md`). Carnelian does not publish signed binary installers or an automatic update feed.

- Set `"lib_dirs"` in run configs only to trusted ROCm or Python venv library paths, because the server prepends them to `LD_LIBRARY_PATH` when launching the engine.
- Starting the server never silently downloads weights or updates. Model GGUFs, EXL3 checkpoints, and DFlash2 files are fetched explicitly via the setup commands in [docs/AGENT_SETUP.md](../docs/AGENT_SETUP.md).

### How far to trust `curl | sh` and `irm | iex`

Carnelian does not ship or host `curl | sh` or `irm | iex` install scripts. Follow the source build steps in [docs/AGENT_SETUP.md](../docs/AGENT_SETUP.md) and [README.md](../README.md).

References to `install.sh` and `install.ps1` in inherited Strata docs (`AGENTS.md`, `docs/INSTALL.md`, `docs/AI_SETUP.md`) download upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) releases, not Carnelian binaries. If you install upstream Strata that way, download the script first, inspect what it runs, or review [upstream Strata's security policy](https://github.com/Niko1221/Strata/blob/main/.github/SECURITY.md) before running it.

Carnelian has not had an external security audit. Details on network calls, downloaded artifacts, and local storage are documented in [docs/SAFETY.md](../docs/SAFETY.md).
