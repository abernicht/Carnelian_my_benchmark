# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 5800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 62.7 GiB; storage: sda     ST1000DM010-2EP102      sata; nvme1n1 Samsung SSD 980 PRO 1TB nvme; nvme0n1 WD_BLACK SN850X 1000GB  nvme
- OS: Linux 7.0.0-44-generic; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-gsq-rco-iq3_s
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 207.9 (167.0-306.7) | 0.14 (0.13-0.17) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 5176.4 (5033.8-5584.9) | not measured | 0.79 (0.73-0.81) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 5696.1 (5349.8-5713.0) | not measured | 2.84 (2.83-3.02) |
| agent session, follow-up turns | 15460 (15452-15466) at the last turn | see below | up to 64 | 3 | see below | 198.4 (165.6-259.8) | 0.61 (0.35-0.96) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.2 % (71.2-71.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14671 (14671-14671) new tokens of the files are read once); first turn (nothing cached) first token: 0.44 s (0.27-0.47). Corpus: `repo_docs` (cf92d7504a43) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2085.6 | 0.274 | 173.9 |
| 1 | 5537 | 557 | 4980 | 5515.6 | 0.922 | 200.4 |
| 2 | 7071 | 5600 | 1471 | 4126.2 | 0.373 | 181.0 |
| 3 | 10364 | 7133 | 3231 | 5008.5 | 0.664 | 224.0 |
| 4 | 12486 | 10418 | 2068 | 4534.1 | 0.476 | 191.2 |
| 5 | 15466 | 12540 | 2926 | 4932.6 | 0.614 | 226.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 34 s.
