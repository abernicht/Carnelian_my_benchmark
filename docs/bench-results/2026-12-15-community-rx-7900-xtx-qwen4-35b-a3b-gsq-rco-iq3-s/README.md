# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-15 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 5 7600X 6-Core Processor (? cores, 12 threads); installed RAM: 30.5 GiB; storage: zram0; nvme1n1 SPCC M.2 PCIe SSD      nvme; nvme0n1 Lexar SSD ARES PRO 2TB nvme
- OS: Linux 7.3.6-17-omarchy; GPU driver: not read; CUDA (driver supports up to): not read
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 229.6 (208.9-450.7) | 0.12 (0.12-0.14) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 6103.9 (5560.2-6165.6) | not measured | 0.67 (0.66-0.73) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 6681.1 (6385.9-6686.7) | not measured | 2.42 (2.42-2.53) |
| agent session, follow-up turns | 15467 (15462-15470) at the last turn | see below | up to 64 | 3 | see below | 214.9 (192.9-261.3) | 0.55 (0.31-1.04) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.2 % (71.2-71.2); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14690 (14690-14690) new tokens of the files are read once); first turn (nothing cached) first token: 0.32 s (0.27-0.35). Corpus: `repo_docs` (1bc304e77361) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2096.8 | 0.271 | 255.9 |
| 1 | 5556 | 557 | 4999 | 4897.1 | 1.037 | 250.5 |
| 2 | 7090 | 5619 | 1471 | 3664.7 | 0.415 | 214.3 |
| 3 | 10371 | 7140 | 3231 | 4471.4 | 0.738 | 213.9 |
| 4 | 12491 | 10423 | 2068 | 3843.9 | 0.553 | 204.2 |
| 5 | 15462 | 12536 | 2926 | 4523.8 | 0.662 | 192.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 29 s.
