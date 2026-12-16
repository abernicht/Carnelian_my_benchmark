<p align="center">
  <img src="docs/assets/carnelian-hero-v0.2.32.svg" alt="Carnelian — AMD RX 7900 XTX (gfx1100) fork of Strata synced to v0.2.32" width="100%" />
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#where-the-time-goes">Bottlenecks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#recommended-settings">Settings</a> ·
  <a href="docs/RX7900XTX.md">Deep Dive</a> ·
  <a href="docs/AGENT_SETUP.md">Agent Guide</a> ·
  <a href="docs/VERSIONING.md">Versioning</a>
</p>

> **Carnelian** (`2026.12.3`) tunes [Strata](https://github.com/Niko1221/Strata) (`v0.2.32` / engine `0.1.82`) specifically for a single **AMD Radeon RX 7900 XTX** (`gfx1100`, 24 GB) on Linux + ROCm — adding fused `IQ2/IQ3/IQ4_XS` WMMA prefill (`STRATA_NH_IQD`), smart Wave32 DPP `Q6_K` output-head dispatch (`STRATA_Q6_RDNA_WIDE`), Wave32 `IQ2/IQ3` DPP + non-temporal MoE decode (`STRATA_HIP_WAVE32_KERNELS` + `STRATA_IQ_NT`), **DFlash2** speculative decoding, **stackable PEFT & GGUF LoRA adapters** (including 3D routed-expert `down_proj`), **opt-in Loop Transformer** (`T=2`), and **EXL3 2.68 bpw** expert packs.

<details>
<summary><b>What's New in Carnelian 2026.12.3</b> — Stackable PEFT &amp; GGUF LoRAs + 4.4–5.1× faster LoRA kernels</summary>

- **`2026.12.3` (16 Dec 2026) — Stackable PEFT & GGUF LoRAs (`--lora`):**
  - First-class single-pass (`T=1`) LoRA support for **Hugging Face PEFT** (`.safetensors` + `adapter_config.json`) and **llama.cpp `.gguf`** adapters across all 13 dense projections, **3D routed-expert `down_proj`**, and `lm_head` — with rank-axis stacking (`--lora A --lora B:0.8`), automatic GDN splitting & V-head permutation, exact-zero pruning, DFlash2/MTP compatibility, CPU partial-residency fallback, and session-cache fingerprinting (**zero overhead & bit-identical when unloaded**).
  - **Custom `gfx1100` LoRA runtime (zero `hipBLAS` / FP16 staging):** transposed `[rank, out_dim]` / `[E, rank, n_embd]` coalesced layouts, `STRATA_SIDE_MIXER=2` + `STRATA_SH_STREAM=1` kept active for all static LoRAs via 3 per-stream scratch slots (~96 KiB), single-launch `lora_gdn_ab_add_epilogue` & paired `lora_add_pair`, wave-portable BF16/FP16 prefill kernels restoring all 7 cat/BF16 GEMM fusions + FP16 `dm` (`want_dm_f16`), and a `kGdnQkv` prefill stride fix.
  - **Measured RX 7900 XTX impact:** cuts 310-hook decode verify overhead **4.7×** (`+29.7% → +6.4%`) and 16K cold prefill overhead **4.4–5.1×** while freeing `14–58 MiB` VRAM — Pi-Agent v5 **`264.0 tok/s` / `5,912 pf16k`**, Pi-Agent + rockerBOO **`279.3 tok/s` / `5,887 pf16k`**, Pi-Agent + nchapman 3D MoE **`269.6 tok/s` / `5,821 pf16k`**, rockerBOO Heretic **`281.1 tok/s` / `6,223 pf16k`**. ([Details & full table](docs/RX7900XTX.md#carnelian-2026123--stackable-peft--gguf-lora-adapters-16-december-2026))
- **`2026.12.2` (16 Dec 2026) — Sync to upstream Strata `v0.2.32` & Wave32 DPP default:**
  - Merged 577 upstream commits (engine `0.1.82`), PR #8's 62-row Qwen4 `gfx1100` hipBLASLt tuning table (`5.71K` steady 4K cold prefill), and promoted `-DSTRATA_HIP_WAVE32_KERNELS=ON` to default on `gfx1100` (`+0.8–1.3%` bit-exact: Qwen4 MTP `<think>` **`311.7 tok/s`**, DFlash2 **`301.9 tok/s`** peak `351.4`, Flash-Next EXL3 **`149.1 tok/s`**). ([Details](docs/RX7900XTX.md#carnelian-2026122--sync-to-upstream-v0232-gsq-rco-iq3_s--exl3-268-16-december-2026))
- **`2026.12.1` (8–9 Dec 2026) — `GSQ-RCO IQ3_S`, `STRATA_IQ_NT=2`, `STRATA_NH_IQD=1` & `STRATA_Q6_RDNA_WIDE=1`:**
  - Initial CalVer Carnelian release synced to `v0.2.29` with fused `IQ2/IQ3/IQ4_XS` WMMA prefill (`6.4×` faster 4K MoE), Wave32 DPP `Q6_K` output head (`758 GB/s`, `−398 MiB` VRAM), non-temporal `IQ2/IQ3` + DFlash2 loads (`+2.0–2.3%` bit-exact), DFlash2, Loop `T=2`, and EXL3 2.68 experts. ([Details](docs/RX7900XTX.md#sync-to-upstream-v0229--gsq-rco-iq3_s-8-december-2026))

</details>

---

## Benchmarks

<p align="center">
  <img src="docs/assets/rx7900xtx-v0.2.32-benchmarks.svg" alt="Carnelian RX 7900 XTX v0.2.32 Benchmark Dashboard" width="100%" />
</p>

*Idle host · RX 7900 XTX (stock 327 W TDP, `940.3 GB/s` RO VRAM BW `nt` / `919 GB/s` cached) · Ryzen 7 9800X3D · 62.4 GiB DDR5 · ROCm 10.2 · `N=6` fixed greedy panel (256 tok), cold prefill (`--prompt-cache 0`).*

| Model (`GSQ-RCO IQ3_S` / `EXL3`) | Mode | Direct Decode | `<think>` Decode | Cold Prefill (4K / 16K) | VRAM Experts / Free | Long-Context Needle |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | Baseline (`v0.2.29`, `--spec 3`) | 248.2 tok/s | 263.8 tok/s | 2.67K / 4.76K tok/s | 10,240/10,240 · 4.5 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **MTP** (`blk.40`, `--spec 5`) | 292.5 tok/s *(pk 346.7)* | **311.7 tok/s** *(pk 334.8)* | **5.00K** *(5.71K‡)* / 6.21K tok/s | 10,240/10,240 · 5.1 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **DFlash2 Q8** (`--spec 6`) | **301.9 tok/s** *(pk **351.4**)* | **302.3 tok/s** *(pk 349.4)* | 4.90K *(5.71K‡)* / **6.24K** tok/s* | 10,240/10,240 · **5.3 GiB** | **64K & 250K PASS** |
| **Flash-Next 125B** (`IQ3_S`) | Baseline (`v0.2.29`, `--spec 6`) | 122.4 tok/s | — | 2.18K / 3.52K tok/s | 8,600/24,576 · 0.67 GiB | — |
| **Flash-Next 125B** (`IQ3_S`) | **MTP** (`--spec 5`) | 134.4 tok/s *(pk 147.3)* | 128.0 tok/s *(pk 149.9)* | **2.10K / 3.40K** tok/s* | 8,925/24,576 · 0.81 GiB | — |
| **Flash-Next 125B** (`IQ3_S`) | **DFlash2 Q4** (`--spec 6`) | **143.5 tok/s** *(pk 155.4)* | **133.3 tok/s** *(pk **166.3**)* | 1.95K / 3.10K tok/s | **9,194**/24,576 · 0.65 GiB | **64K PASS** |
| **Flash-Next 125B** (`EXL3 2.68`) | **DFlash2 Q4** (`--spec 6`) | **149.1 tok/s** *(pk **166.9**)* | — | **2.32K** / 2.87K tok/s | **11,641**/24,576 · 0.76 GiB | — |

*\*Opt-in `STRATA_GDN_CHUNKED=1` lifts Qwen4-35B prefill to **5.31K / 6.74K tok/s** (**99.0%** of the 6.81K practical ceiling) and Flash-Next MTP to **2.17K / 3.57K tok/s** (kept opt-in to hold default 4K KLD low). ‡Qwen4 4K first prompt pays a one-time ~70 ms lazy Tensile code-object load for PR #8's 62-row hipBLASLt table; every subsequent unique cold 4K prompt (`--prompt-cache 0`) hits **5.71K tok/s**.*

**Quality gates** (vs untouched `v0.2.29` baseline):
- **Qwen4-35B:** bit-identical first-token logits on all 12 Phase C prompts vs pre-sync `v0.2.29` · PPL `3.780 → 3.764` (`-0.42%`, 97.1% top-1) · 64K needle `6,286 pf / 387.7 dec` & 250K `int8` KV needle `5,592 pf / 322.0 dec` (both 2/2 PASS).
- **Flash-Next 125B:** `12/12` (100%) full-vocab top-1 match · short mean KLD `0.00010` · PPL `3.825 → 3.837` (`+0.31%`, 95% CI `[-1.22%, +1.87%]`) · **48/48 bit-exact** `STRATA_CPU_PARITY=1` placement parity (`8000` vs `2000` slots) on both `IQ3_S` and `EXL3 2.68` · 64K KV-streaming needle `3,587 pf / 116.8 dec` (2/2 PASS).

---

## Where the Time Goes

<p align="center">
  <img src="docs/assets/rx7900xtx-bottleneck-anatomy.svg" alt="Carnelian Per-Stage VRAM Bandwidth and Flash-Next Window Anatomy" width="100%" />
</p>

| What Carnelian enables by default on `gfx1100` | Scope | Effect |
| --- | --- | --- |
| `STRATA_NH_IQD=1` | `q4_lite` | Fuses `IQ2/IQ3/IQ4_XS` 256-superblock `down` in `native_h11p_kernel` (**39/40 layers**, 4K MoE **6.4×** faster) |
| `STRATA_Q6_RDNA_WIDE=1` | Both | Routes ≥100K `Q6_K` heads to Wave32 DPP `rdna_q6k_mmvq` (`0.81 → 0.55 ms` = `758 GB/s`, **80.6% BW**, **−398 MiB** VRAM); keeps small MTP heads packed |
| `STRATA_HIP_WAVE32_KERNELS=ON` *(build default on `gfx1100`)* | Both | RDNA3 DPP butterflies (`permlanex16` + `update_dpp`), 1-cycle `v_perm_b32`/`v_mul_i32_i24` sign & scale math, and LDS-only staging barriers (`+0.8–1.3%` bit-exact across Qwen4 & Flash-Next, `48/48` CPU/GPU parity) |
| `STRATA_IQ_NT=2` + `STRATA_DF2_NT=1` | `q4_lite` | Wide unaligned non-temporal loads + SWAR sign negation (`iq2_swar_neg`, halves `IQ3_S`/`IQ3_XXS` LDS grids) for `IQ2/IQ3` MoE decode + non-temporal DFlash2 Q8 weight loads (**+2.0–2.3%**, 24/24 bit-exact) |
| `STRATA_SH_STREAM=1` + `STRATA_SIDE_MIXER=2` | `q4_lite` | Overlaps shared expert & mixer side branches across all 96 CUs (`+8.3%` bit-exact; kept off on partial-residency Flash-Next) |
| `STRATA_ATTN_PRE75=1` + `STRATA_DF_PLE=1` + `STRATA_PF_LEAN_ISSUE=1` + `STRATA_ONE_TOKEN_COMMIT=1` | `q4_lite` | Bit-exact decode & `Q8_0` n-gram PLE overlap (`+1.5%` stacked) |
| `STRATA_QFUSE_HC_LOCAL=0` + `STRATA_ATTN_LANECELL=0` + `STRATA_PF_HCDOWN=1` | `flash_next` | 160-block wide HC kernel across 96 CUs (`+2.3%` bit-exact decode, `+1.8%` 16K prefill) |

*Disable all matrix-core/fast defaults with `STRATA_GFX11_WMMA_DEFAULTS=0` or every RDNA3 switch with `STRATA_GFX11_DEFAULTS=0`.*

---

## Quick Start

### Requirements

| Component | Recommended |
| --- | --- |
| **GPU** | AMD Radeon **RX 7900 XTX** (`gfx1100`, 24 GB) — other GPUs should use [upstream Strata](https://github.com/Niko1221/Strata) |
| **RAM** | 64 GB DDR5 for `IQ3_S` (~11 GB less with EXL3 experts; Qwen4-35B fits 100% in VRAM + 21 GB RAM for `Q8_0` n-gram) |
| **CPU** | x86-64 with AVX2 (**AVX-512** on Zen 4/5 for CPU parity build & EXL3) |
| **OS / Stack** | Linux · ROCm 10.2 · ~80 GB free SSD space |

### Option A — Automated setup with an AI coding agent

Paste into Claude Code, Codex, Antigravity, Cursor, or OpenCode (full runbook: **[docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)**):

```text
Clone https://github.com/android-imdad/Carnelian.git and follow docs/AGENT_SETUP.md to build Carnelian for my RX 7900 XTX, download and prepare Qwen4-35B-A3B with DFlash2 Q8, and start + verify the server on port 8080.
```

### Option B — Build from source

```bash
git clone https://github.com/android-imdad/Carnelian.git && cd Carnelian
./setup.sh   # downloads model & base config

# Qwen4-35B-A3B (q4_lite — includes DFlash2 & optional Loop support)
cmake -S engine -B build-q4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata -j$(nproc)

# Qwen3.8-Flash-Next 125B (add -DSTRATA_SWIGLU_SEXP to CMAKE_HIP_FLAGS for CPU/GPU parity)
cmake -S engine -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-hip --target strata -j$(nproc)
```

Serve via `./setup.sh` (OpenAI API at `/v1`, Anthropic API at `/v1/messages` on `127.0.0.1:8080`), or run `./bench.sh` to measure your card.

---

## Recommended Settings

All core `gfx1100` kernel flags are **on by default**. Point `"exe"` in your `strata-*.json` config at your built binary and add the drafting args below:

| Model / Profile | Key `args` | Key extra `env` |
| --- | --- | --- |
| **Qwen4-35B** · DFlash2 *(best direct)* | `--kv int8 --max-context 262144 --draft dflash2 --draft-model dflash2-qwen4-q8.pack --draft-tap block-input --draft-fallback none --spec 6 --draft-cap 6 --spec-min-p 0 --draft-conf 0.40 --lookup-chain 3 --mtp-draft-vocab draft_vocab_en.bin` | `STRATA_HIPBLASLT_TUNING` |
| **Qwen4-35B** · MTP *(best `<think>`)* | `--kv int8 --max-context 262144 --mtp mtp-rt-native --mtp-draft-vocab draft_vocab_en.bin --spec 5 --spec-min-p 0.5` | `STRATA_HIPBLASLT_TUNING` |
| **Flash-Next 125B** · DFlash2 *(best decode)* | `--kv int8 --kv-resident 32768 --vram-reserve-mib 768 --draft dflash2 --draft-model flash-next-dflash2-q4-q4sel.pack --draft-tap output --draft-fallback none --spec 6 --draft-cap 6 --spec-min-p 0 --draft-conf 0.50 --lookup-chain 3 --mtp-draft-vocab draft_vocab_en_agent.bin` | `STRATA_CPU_PARITY=1` *(parity build)*, `STRATA_PCIE_USAGE=1`, `STRATA_PCIE_KEEP=96` |
| **Flash-Next 125B** · MTP *(best prefill)* | `--kv int8 --kv-resident 32768 --mtp rt --mtp-draft-vocab draft_vocab_en_agent.bin --spec 5 --spec-min-p 0.5 --lookup-chain 3` | Same + `STRATA_SPEC_CUM=0.5` |

> **Guardrails:** Never set `STRATA_COPY_HIP_PRIO=1` or `STRATA_FUSE_HEAD_GR=1` (breaks perplexity). Keep `STRATA_SH_STREAM` and `STRATA_SIDE_MIXER` **off** on partial-residency Flash-Next (deadlocks doorbell spin graphs `#267`). Avoid `--kv q4_0` on Qwen4-35B `IQ3_S` (`-12.9%` decode; full 262K `int8` KV already fits with `5.2 GiB` free).

<details>
<summary><b>Full Flash-Next env block, strict non-WMMA exact mode &amp; opt-in prefill</b></summary>

```json
"STRATA_WAIT_FUSE": "1", "STRATA_MMVQ_IL_PLAIN": "1", "STRATA_COMBINE_HITS": "1",
"STRATA_ROUTE_PUB": "1", "STRATA_WAIT_COMBINE": "1", "STRATA_PF_LEAN_ISSUE": "1",
"STRATA_PF_COPY2": "1", "STRATA_IO_THREADS": "64", "STRATA_IQ_MT_MIN": "1",
"STRATA_PCIE_USAGE": "1", "STRATA_PCIE_KEEP": "96", "STRATA_GFX11_CHUNK": "1",
"STRATA_DF_PLE": "1", "STRATA_ATTN_PRE75": "1"
```

- **Faster opt-in prefill:** add `"STRATA_GDN_CHUNKED": "1"` (`+6–8%` 16K prefill; bit-exact decode; occasional higher short/4K KLD).
- **Strict bit-exact non-WMMA mode (matches rocBLAS):** set `STRATA_GFX11_WMMA_DEFAULTS=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0 STRATA_PF_GU_EXACT=1 STRATA_PF_PIECE=8192 STRATA_PF_DOWN_STREAMS=4`.
- **Full flag reference:** [docs/RX7900XTX.md](docs/RX7900XTX.md).

</details>

<details>
<summary><b>Optional add-ons: Stackable LoRA Adapters (PEFT &amp; GGUF), Loop Transformer (T=2) &amp; EXL3 2.68 bpw experts</b></summary>

#### Stackable LoRA Adapters (`--lora`, zero overhead when unloaded)
Carnelian supports single-pass (`T=1`) LoRA adapters in both **Hugging Face PEFT** (directory or `.safetensors` + `adapter_config.json`) and **llama.cpp `.gguf`** formats — covering all 13 dense per-layer projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`), **3D routed-expert `down_proj`** (`mlp.experts` / `ffn_down_exps`), and `lm_head`. Multiple adapters can be **stacked along the rank axis** (e.g. Pi-Agent + Uncensored/Heretic) in one fused kernel pass, with automatic fused GDN splitting, GDN V-head permutation, exact-zero pruning, HIP-graph-safe decode kernels, DFlash2/MTP compatibility, and session cache fingerprinting:

```bash
# CLI (repeatable --lora PATH[:SCALE] + optional global --lora-scale)
strata ... --lora /path/to/Qwen4-35B-A3B-Pi-Agent-LoRA --lora /path/to/Qwen4-35B-A3B-heretic-ara-lora:0.8

# Or in strata-*.json (server config):
"loras": [
  "/path/to/Qwen4-35B-A3B-Pi-Agent-LoRA",
  {"path": "/path/to/Qwen4-35B-A3B-heretic-ara-lora", "scale": 0.8}
]
```

Measured on RX 7900 XTX (`Qwen4-35B-A3B GSQ-RCO IQ3_S`, DFlash2 Q8 `--spec 6`, 6-prompt 256-tok greedy panel, `--prompt-cache 0`):

| Adapter(s) | Decode Med (Peak) | Verify / Window | Cold Prefill (4K / 16K) | Free VRAM |
| --- | ---: | ---: | ---: | ---: |
| **Baseline (no LoRA)** | **300.9 tok/s** *(350.4)* | `7.86 / 9.00 ms` | **4,941 / 6,244 tok/s** | 5,358 MiB |
| **rockerBOO Heretic v2-t38** *(r=50, dense, 69 zero-pruned)* | **281.1 tok/s** *(326.6)* | **`7.74 / 8.84 ms`** | **4,923 / 6,223 tok/s** | 5,348 MiB |
| **nchapman Heretic** *(r=2, dense + 31 3D MoE layers)* | **276.2 tok/s** *(**365.9**)* | `8.37 / 9.50 ms` | 4,863 / 6,090 tok/s | 5,278 MiB |
| **OpenUncensored** *(r=2, dense + 26 3D MoE layers)* | **259.3 tok/s** *(310.2)* | `8.23 / 9.36 ms` | 4,844 / 6,109 tok/s | 5,314 MiB |
| **Pi-Agent v5** *(r=8, 310 dense hooks)* | **264.0 tok/s** *(350.4)* | `8.36 / 9.49 ms` | 4,753 / 5,912 tok/s | 5,340 MiB |
| **Stacked: Pi-Agent v5 + rockerBOO Heretic** | **279.3 tok/s** *(341.4)* | `8.44 / 9.57 ms` | 4,727 / 5,887 tok/s | 5,330 MiB |
| **Stacked: Pi-Agent v5 + nchapman Heretic** *(dense + 3D MoE)* | **269.6 tok/s** *(357.6)* | `8.71 / 9.85 ms` | 4,669 / 5,821 tok/s | 5,260 MiB |

Details & parity checks: [docs/RX7900XTX.md](docs/RX7900XTX.md#carnelian-2026123--stackable-peft--gguf-lora-adapters-16-december-2026).

#### Loop Transformer (`Qwen4-35B-A3B`, off by default)
Carnelian enables Loop on AMD HIP GGUF (`("gguf", "hip"): True`), retains `STRATA_SIDE_MIXER=2` (`+6.9%` bit-exact), and pairs `T=2` (56 effective layers) with MTP (**156.3 tok/s**) or DFlash2 (**163.8** direct / **214.4** `<think>` / **267.5** peak tok/s on `UD-IQ4_XS`). Add `--loop on` or:
```json
"--loop-adapter", "/path/to/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal", "--vram-reserve-mib", "512"
```
Set `"loop_direct_t1": true` to bypass to bit-exact single-pass (`T=1`) automatically when thinking is off. See [Loop quality evaluation](docs/RX7900XTX.md#loop-transformer-quality--thinking-efficiency-evaluation).

#### EXL3 2.68 bpw Experts (`Flash-Next 125B`, `-22%` size)
Swaps the 24,576 routed experts (`50.3 → 39.5 GB`, `8,796 → 11,150` VRAM slots, **−5.2%** better code/doc PPL):
```bash
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 2.68bpw_h6_ng8 \
  --exclude ngram_embedding.safetensors --local-dir models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8
python tools/exl3_pack.py --exl3 models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8 \
  --base <iq3_s_pack> --out <exl3_pack> --check
```
Use the parity build (`build-sexp`) with `STRATA_CPU_PARITY=1` and `STRATA_PREFILL_RING=512`.

</details>

<details>
<summary><b>Historical benchmarks (v0.2.29 · v0.2.28 UD-IQ4_XS + Loop · v0.2.27 · v0.2.4.1)</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-v0.2.29-benchmarks.svg" alt="Historical v0.2.29 GSQ-RCO IQ3_S Benchmark Dashboard" width="100%" />
</p>

- **v0.2.29 (`GSQ-RCO IQ3_S`, 8–9 Dec 2026):** Qwen4-35B DFlash2 Q8 `301.7` direct (`pk 347.0`) / `299.7` `<think>`, MTP `290.2` / `308.1` `<think>`, 4K/16K prefill `5.51K / 6.27K` (`6.68K` opt-in `GDN_CHUNKED`); Flash-Next 125B DFlash2 Q4 `144.3` direct / `130.3` `<think>`, MTP `134.3` / `125.1` `<think>`. Details: [docs/RX7900XTX.md](docs/RX7900XTX.md#sync-to-upstream-v0229--gsq-rco-iq3_s-8-december-2026).

- **v0.2.28 (`Qwen4-35B UD-IQ4_XS`, 5 Dec 2026):** Upstream `--spec 2` `127.4 tok/s` → Fork MTP `214.8 tok/s` sampled (`241.8` greedy) → DFlash2 Q8 `270.7` greedy (`310.9` `<think>`, peak `435.0`); Loop `T=2` + DFlash2 `163.8` (`214.4` `<think>`, `296.1` `loop_passes=1` bypass); 4K/16K/32K prefill `2.77K/4.00K/4.29K → 5.93K/6.39K/6.35K`. Details: [docs/RX7900XTX.md](docs/RX7900XTX.md#qwen4-35b-a3b-q4_lite-ud-iq4_xs-on-rx-7900-xtx-5-december-2026).
- **v0.2.27 (`Flash-Next 125B`, 3 alternating rounds, 5 Dec 2026):** Short chat `89.6 → 111.3 tok/s` (`+24.2%`, EXL3 **114.5** `+27.8%`), TTFT `0.40 → 0.29 s`, 4K `1,845 → 2,175 tok/s` (`+17.9%`), 16K `3,422 → 3,573 tok/s`, agent `100.2 → 112.2 tok/s` (EXL3 **113.7**). Report: [2026-12-05-0.2.27](docs/bench-results/2026-12-05-community-rx-7900-xtx-gfx1100-0.2.27/).
- **v0.2.4.1 (strict non-WMMA baseline, Oct 2026):** Short chat `82.6 → 97.5 tok/s` (`+18%`), 4K/16K/32K `+34% / +39% / +42%`. Report: [2026-10-24-0.2.4](docs/bench-results/2026-10-24-community-rx-7900-xtx-gfx1100-0.2.4/).

</details>

<details>
<summary><b>Why a separate fork?</b></summary>

1. **Card-specific tuning:** Includes a Tensile-tuned `gfx1100` kernel and Linux ROCm defaults validated on one RX 7900 XTX (`docs/RX7900XTX.md`).
2. **Opt-in CPU/GPU parity (`-DSTRATA_SWIGLU_SEXP`):** Keeps CPU expert rows bit-identical to GPU kernels across placements (`AVX-512` required; shifts baseline PPL once `4.425 → 4.469`).
3. **Fast release cadence:** Tracks upstream Strata (`v0.2.32`) cleanly; everything is MIT licensed for upstream reuse.

</details>

---

## Credits & License

Built on **[Strata](https://github.com/Niko1221/Strata)** by [Niko](https://github.com/Niko1221) and contributors · Models by the [Qwen team](https://huggingface.co/Qwen) · Quants by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), Unsloth, and [turboderp (`exllamav3`)](https://github.com/turboderp-org/exllamav3) · DFlash2 drafters by [RadixArk](https://huggingface.co/RadixArk) and [incoai](https://huggingface.co/incoai) · Parts from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).
Open source under the **[MIT License](LICENSE)** ([full credits & model licenses](docs/HOW_IT_WORKS.md#credits)) · [Contributing](.github/CONTRIBUTING.md) · [Security](.github/SECURITY.md) · [Versioning](docs/VERSIONING.md) · Issues with Carnelian changes: [open an issue here](https://github.com/android-imdad/Carnelian/issues).
