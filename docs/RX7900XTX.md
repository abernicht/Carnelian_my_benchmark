# Carnelian — RX 7900 XTX (gfx1100) edition

This branch (`rx7900xtx`) is upstream Strata plus speedups measured on one AMD Radeon RX 7900 XTX. Every change keeps
the model's output **bit-identical**: reading the same texts, the engine with them gives the same log-probabilities
and the same top token at every position as the engine without them, so the same perplexity. Nothing here trades quality for speed. The exceptions are opt-in:
part 4 (`-DSTRATA_SWIGLU_SEXP` + `STRATA_CPU_PARITY=1`) shifts the output once against today's engine so that from then
on it no longer depends on where the experts sit, and part 8's EXL3 pack is another quantization of the experts
(22% smaller, perplexity within 0.2% on chat and 5% lower on long code and docs, faster).

Measured on: RX 7900 XTX 24 GB (gfx1100), Ryzen 7 9800X3D, 62 GiB RAM, Linux 7.2, ROCm 10.2 (TheRock nightly
10.2.0a20260930), Qwen3.8-Flash-Next GSQ-RCO IQ3_S, 262,144-token context, no control vector.

## Results

### Carnelian `2026.12.2` — Sync to upstream v0.2.32 (`GSQ-RCO IQ3_S` & `EXL3 2.68`, 16 December 2026)

Fast-forwarded `rx7900xtx` (`v2026.12.1` + PRs #3–#9, including PR #8's 62-row Qwen4 `gfx1100` hipBLASLt tuning table), merged upstream Strata `v0.2.32` (`16d6fc8db`, 577 commits, engine `0.1.82`), and promoted upstream's `-DSTRATA_HIP_WAVE32_KERNELS=ON` (`STRATA_IQ_W32` + `STRATA_IQ_W32_DPP` + `iq_sync_lds`) to default ON on `gfx1100` after verifying bit-exactness across both models (`N=6` fixed greedy panel, 256 tok, `--prompt-cache 0`, stock `327 W` TDP, idle host):

| Model (`GSQ-RCO IQ3_S` / `EXL3`) | Mode | Direct Decode | `<think>` Decode | Cold Prefill (4K / 16K) | VRAM Experts / Free | Needle Retrieval |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **MTP** (`mtp-rt-native`, `--spec 5`) | **292.5** *(pk 346.7)* | **311.7** *(pk 334.8, bit-exact)* | 4,998 *(5,706‡)* / **6,208** tok/s | 10,240/10,240 · 5.1 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **DFlash2 Q8** (`--spec 6`, conf `0.40`, lc `3`) | **301.9** *(pk **351.4**)* | **302.3** *(pk 349.4)* | 4,896 *(5,706‡)* / **6,244** tok/s* | 10,240/10,240 · **5.3 GiB** | **64K (387.7 t/s) & 250K (322.0 t/s) PASS** |
| **Flash-Next 125B** (`IQ3_S`) | **MTP** (`--spec 5`) | **134.4** *(pk 147.3)* | **128.0** *(pk 149.9)* | **2,099 / 3,397** tok/s* | 8,925/24,576 · 0.81 GiB | — |
| **Flash-Next 125B** (`IQ3_S`) | **DFlash2 Q4** (`q4-q4sel`, `--spec 6`, conf `0.50`, lc `3`) | **143.5** *(pk 155.4)* | **133.3** *(pk **166.3**)* | 1,953 / 3,105 tok/s | **9,194**/24,576 · 0.65 GiB | **64K (3,587 pf / 116.8 dec) PASS** |
| **Flash-Next 125B** (`EXL3 2.68`) | **DFlash2 Q4** (`q4-q4sel`, `--spec 6`, `PF_RING=512`) | **149.1** *(pk **166.9**)* | — | **2,316** / 2,872 tok/s | **11,641**/24,576 (`95.2%` hit) · 0.76 GiB | — |

*\*Opt-in `STRATA_GDN_CHUNKED=1` lifts Qwen4-35B 16K prefill to **6,741 tok/s** (`99.0%` of the `6,810` practical ceiling; 4K `5,242–5,309` first-call) and Flash-Next MTP to **2,168 / 3,573 tok/s** (DFlash2 `144.1` dec, `2,026 / 3,255` pf). ‡PR #8's 62-row hipBLASLt table pays a one-time `~70 ms` lazy Tensile code-object load on the very first 4K prompt (`4,896 tok/s`); every subsequent unique cold 4K prompt (`--prompt-cache 0`) hits **5,706 tok/s** (`5,775` engine-measured).*

Merge fixes & new gains verified on `v0.2.32`:
- **`STRATA_HIP_WAVE32_KERNELS=ON` default on `gfx1100`** (`engine/cmake/hip_backend.cmake`, `engine/src/kernels/cuda/iq_kernels.cu`): enables RDNA3 DPP warp/subwarp butterflies (`permlanex16` + `update_dpp`), 1-cycle `v_perm_b32` / `v_mul_i32_i24` sign & scale math, and LDS-only staging barriers (`hip_lds_barrier`) alongside Carnelian's `HIP_NT`. C-X-C gains: Qwen4 MTP `<think>` **`308.2 → 311.7 tok/s` (`+1.12%`, bit-exact)**, MTP direct **`289.5 → 293.2` (`+1.28%`, bit-exact)**, DFlash2 `<think>` **`299.3 → 301.6` (`+0.77%`, bit-exact)**, DFlash2 verify **`7.94 → 7.83 ms` (`8.96 ms/win`, peak `351.4`)**; Flash-Next MTP direct **`133.5 → 135.0` (`+1.13%`, bit-exact)**, DFlash2 verify **`18.49 → 18.28 ms`**.
- **Preserved `-DSTRATA_HIP_MMVQ_IL` `gfx1100` `cc=110` tables** (`engine/src/kernels/cuda/native_mmvq.cu`): caught and fixed an auto-merged upstream change in `il_cc()` / `il_arch_ok()` that disabled `native_mmvq_il` on HIP unless `STRATA_HIP_MMVQ_IL=1` was set in the environment and hardcoded `cc=80` (bypassing `kIlRows_110` / `kIlpRows_110`).
- **Unified v6 EXL3 + Q4S expert layout & CPU stubs** (`engine/src/kernels/cpu/expert_layout.cpp`, `native_expert.cpp`, `engine/src/core/gfx11_extra_test.cpp`): kept EXL3 alongside upstream's `.strata` Q4S under layout v6 and added `!STRATA_NATIVE_EXPERTS` `exl3c::` stubs so `tools/check --only cmake-cpu` links and passes **219/219** CTest cases cleanly.
- **Correctness & parity gates:** `dflash2_ring_test` bitwise PASS on both Q8 and Q4 packs; **48/48 bit-exact** `STRATA_CPU_PARITY=1` placement parity (`8000` vs `2000` slots, and `w32on` vs `w32off`) on both Flash-Next `IQ3_S` and `EXL3 2.68`; Loop `T=2` + DFlash2 Q8 smoke PASS; Qwen4-35B Phase C bit-identical on all 12 first-token logits vs pre-sync `v0.2.29` (PPL `3.780 → 3.764`, `-0.42%`); Flash-Next Phase C `12/12` top-1 match vs untouched `v0.2.29` (short mean KLD `0.00010`, PPL `3.825 → 3.837`, `+0.31%`).

### Carnelian `2026.12.3` — Stackable PEFT & GGUF LoRA Adapters (16 December 2026)

Added first-class single-pass (`T=1`) LoRA support completely decoupled from `STRATA_WITH_LOOP` (zero overhead and bit-identical when unloaded), supporting repeatable `--lora PATH[:SCALE]` and `--lora-scale F` on both `strata` CLI and `terminal/serve/server.py` (plus `"lora"` / `"loras"` / `"lora_scale"` config JSON keys):

- **Formats & normalization (`engine/include/strata/core/lora_loader.hpp`, `engine/src/core/lora_loader.cpp`):** loads both **Hugging Face PEFT** (directory or `.safetensors` + sibling `adapter_config.json`, `F32`/`BF16`/`F16`, `use_rslora`, `alpha_pattern`, `rank_pattern`, `target_parameters`; explicitly rejects unsupported `use_dora=true` / `lora_bias=true` / `bias!="none"`) and **llama.cpp `.gguf`** adapters (`F32`/`F16`/`BF16`, `adapter.lora.alpha`). Automatically splits fused GGUF `attn_qkv_gate` and `ssm_beta_alpha` tensors with block-diagonal rank compaction (`2*r -> r`), applies exact GDN V-head permutation (`[h_k, v_per_k] <-> [v_per_k, h_k]`) between HF PEFT and GGUF tiled kernel layouts, normalizes PEFT `ParamWrapper` 3D routed-expert `mlp.experts.lora_B` (`[n_embd, r, E] -> [E, n_embd, r]`) to match GGUF `ffn_down_exps`, prunes exact-zero tensors (e.g. 69 of 80 layers in `rockerboo-v2-t38`), stacks arbitrary adapters along the rank axis (`A = vstack`, `B_eff = hstack`), and computes a 64-bit FNV-1a fingerprint mixed into `SessionFileIdentity` so cached/spilled sessions never collide across adapter stacks.
- **Optimized HIP-graph-safe GPU & CPU runtime (`engine/include/strata/kernels/lora_adapter.hpp`, `engine/src/kernels/cuda/lora_adapter.cu`, `verify.cpp`, `shared_expert.cu`, `prefill.cpp`, `pool.cpp`):** hooks all 13 dense per-layer projections, global `lm_head`, and 3D routed-expert `down_proj` across decode (`lora_moe_down_add_q8_1`), prefill (`fused_l` `ActI8`/`FP16`, `fz_staged`, `wmma_l`, `use_mmq`, FP16 single-expert, and peer GPU), and partial-residency CPU `ExpertPool` (`lora_moe_down_add_host`). Weights are uploaded with transposed `[rank, out_dim]` (`b_eff`) and `[E, rank, n_embd]` (`b_eff_f16`) layouts for 100% coalesced `float4`/`uint2` loads with zero `hipBLAS` or FP16 staging overhead (saving 14–58 MiB VRAM). Decode keeps **`STRATA_SIDE_MIXER=2`**, **`STRATA_SH_STREAM=1`**, and **`gdn_coop`** active for **all** static LoRAs via 3 tiny per-stream scratch slots (`cs`, `sh_cs_`, `side2_`, ~96 KiB total), high-CU 2-stage vectorized kernels, single-launch `lora_gdn_ab_add_epilogue` on `side_` (5→1 launches), and paired `lora_add_pair` (`ShGate+ShUp`, `QsaK+QsaV`). Prefill uses custom wave-portable vectorized `FP32`/`FP16`/`BF16` kernels (`lora_add_mixed` reading `m.mixed_bf`/`m.mixed_h` directly), restores all 7 cat/BF16 GEMM fusions (`ab_cat`, `kv_cat`, `rsh_cat`, `sh_cat`, `gdn_y_bf16`, `qsa_o_bf16`, `sh_bf16`) plus 4-row same-expert FP16 `dm` (`want_dm_f16`) for 3D MoE LoRA, and fixes a shadowed-`C` `y_ld` stride bug (`::strata::prefill::C = 8192`) on `kGdnQkv`.

Benchmarked on RX 7900 XTX (`Qwen4-35B-A3B GSQ-RCO IQ3_S`, DFlash2 Q8 `--spec 6`, `N=6` fixed greedy panel 256 tok, cold prefill `--prompt-cache 0`, idle host):

| Adapter(s) | Format / Targets | Direct Decode (Peak) | Verify / Window (`tok/w`) | Cold Prefill (4K / 16K) | Free VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **Baseline (no LoRA)** | — | **300.9 tok/s** *(350.4)* | `7.86 / 9.00 ms` (`2.69`) | **4,941 / 6,244 tok/s** | 5,358 MiB |
| **rockerBOO Heretic v2-t38** | PEFT/GGUF, `r=50`, 11 active dense (69 pruned) | **281.1 tok/s** *(326.6)* | **`7.74 / 8.84 ms`** (`2.47`) | **4,923 / 6,223 tok/s** | 5,348 MiB |
| **nchapman Heretic** | PEFT/GGUF, `r=2`, 62 dense + 31 3D MoE | **276.2 tok/s** *(**365.9**)* | `8.37 / 9.50 ms` (`2.57`) | 4,863 / 6,090 tok/s | 5,278 MiB |
| **OpenUncensored** | PEFT, `r=2`, 52 dense + 26 3D MoE | **259.3 tok/s** *(310.2)* | `8.23 / 9.36 ms` (`2.43`) | 4,844 / 6,109 tok/s | 5,314 MiB |
| **Pi-Agent v5** (`jamesarslan`) | PEFT/GGUF, `r=8`, 310 dense hooks | **264.0 tok/s** *(350.4)* | `8.36 / 9.49 ms` (`2.50`) | 4,753 / 5,912 tok/s | 5,340 MiB |
| **Stack: Pi-Agent v5 + rockerBOO** | Dense + Dense (`max_r=58`) | **279.3 tok/s** *(341.4)* | `8.44 / 9.57 ms` (`2.67`) | 4,727 / 5,887 tok/s | 5,330 MiB |
| **Stack: Pi-Agent v5 + nchapman** | Dense + 3D MoE (`310` dense + `31` MoE) | **269.6 tok/s** *(357.6)* | `8.71 / 9.85 ms` (`2.68`) | 4,669 / 5,821 tok/s | 5,260 MiB |

*Optimization impact vs initial LoRA implementation (`bdc6db645`): cut 310-hook decode verify overhead **4.7×** (`10.21 → 8.36 ms`, `+29.7% → +6.4%`), lifting Pi-Agent v5 **`226.0 → 264.0 tok/s` (`+16.8%`)**, Pi-Agent + rockerBOO **`230.5 → 279.3 tok/s` (`+21.2%`)**, and Pi-Agent + nchapman **`225.9 → 269.6 tok/s` (`+19.3%`)**; cut 16K cold prefill overhead **4.4×–5.1×** across all adapters (`Pi-Agent` **`4,550 → 5,912`**, `nchapman` **`5,483 → 6,090`**, `OpenUncensored` **`5,603 → 6,109`**, `Pi-Agent + nchapman` **`4,375 → 5,821 tok/s`**).*

Verification: `lora_loader_test` (CTest #115, 47/47 checks including PEFT-vs-GGUF `< 1e-4`/`< 1e-5` parity on all 5 real adapters); `test_lora_args.py` (5/5); `scale=0` bit-identical to baseline (`32/32` tokens); `rockerboo-v2-t38` F32 PEFT vs GGUF bit-exact (`max|Δ|=0.0000`, `cos=1.000000` across all 248,320 logits, `32/32` exact); `jamesarslan-v5` BF16 PEFT vs F16 GGUF `31/32` exact after the `kGdnQkv` `y_ld` fix (`first_diff=31`); prefill-vs-decode `12/12` match on all 6 short (`fz_staged`) and long `1,460`-token (`fused_l`) cases (dense, 3D MoE, and stacked); `STRATA_SIDE_MIXER=2 == 0` bit-exact (`max|Δ|=0.0000`, `32/32` exact on `pi_v5_peft` and `stack_pi_rockerboo`); `STRATA_SH_STREAM=0 == 1` bit-exact (`max|Δ|=0.0000`, `32/32` exact); stacked DFlash2 Q8 == MTP (`32/32` exact); 3D MoE FP16 `dm` (`DM16=1`) deterministic (`max|Δ|=0.0000`, `16/16` exact vs `DM16=0`); CPU partial-residency (`--expert-cache 5000`) `cos=0.999929` (`16/16` exact) vs 100% VRAM.

### Sync to upstream v0.2.29 — GSQ-RCO `IQ3_S` (8 December 2026)

Merged upstream Strata `v0.2.29` (`3f72fa282`, engine `0.1.77`, commit `a006788fe`) and optimized both **Qwen4-35B-A3B `GSQ-RCO IQ3_S`** (`+ Q8_0` n-gram, `100%` VRAM-resident `10,240/10,240` experts in `12.22 GiB`, full `262K int8` KV) and **Qwen3.8-Flash-Next 125B `GSQ-RCO IQ3_S`** (`9,194/24,576` experts resident, `93.1%` hit, `32K/262K` KV streaming) on idle host (`N=6` fixed greedy panel, 256 tok, `--prompt-cache 0`, stock `327 W` TDP, `940.3 GB/s` non-temporal / `919 GB/s` cached RO VRAM BW on 4 GiB random read):

| Model (`GSQ-RCO IQ3_S`) | Mode | Direct Decode | `<think>` Decode | Cold Prefill (4K / 16K) | VRAM Free | Needle Retrieval |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | Baseline (`--spec 3`) | 248.2 tok/s | 263.8 tok/s | 2,670 / 4,757 tok/s | 4.5 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **MTP** (`mtp-rt-native`, `--spec 5`) | 290.2 *(pk 343.2)* | **308.1** *(pk 329.8, bit-exact)* | **5,507** / 6,222 tok/s | 5.1 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **DFlash2 Q8** (`--spec 6`, conf `0.40`, lc `3`) | **301.7** *(pk 347.0)* | 299.7 *(pk 346.1)* | 5,358 / **6,266** tok/s* | **5.3 GiB** | **64K (357.1 t/s) & 250K (311.1 t/s) PASS** |
| **Flash-Next 125B** | Baseline (`--spec 6`) | 122.4 tok/s | — | 2,176 / 3,515 tok/s | 0.67 GiB | — |
| **Flash-Next 125B** | **MTP** (`--spec 5`) | 134.3 tok/s | 125.1 tok/s | **2,208 / 3,580** tok/s* | 0.79 GiB | — |
| **Flash-Next 125B** | **DFlash2 Q4** (`q4-q4sel`, `--spec 6`, conf `0.50`, lc `3`) | **144.3** *(pk 153.4)* | **130.3** tok/s | 2,037 / 3,224 tok/s | 0.63 GiB | **64K (3,554 pf / 117 dec) PASS** |

*\*Opt-in `STRATA_GDN_CHUNKED=1` lifts Qwen4-35B prefill to **5,841 / 6,682 tok/s** (98.1% of the 6,810 tok/s practical ceiling) and Flash-Next MTP to **2,252 / 3,698 tok/s**.*

What was added on top of `v0.2.29`:
- **`STRATA_NH_IQD=1` (`4d757d7dd`, `engine/src/prefill/moe_fused_iq.cu`):** extends `native_h11p_kernel` 256-superblock fused `down` WMMA path to `IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS` (`39/40` Qwen4-35B layers fused; 4K MoE prefill **`1,048 → 164 ms` = 6.4×**).
- **`STRATA_Q6_RDNA_WIDE=1` (`3d3275076`, `engine/src/kernels/cuda/native_mmvq.cu`):** fixes `STRATA_Q6_PACKED=1` shadowing on `n_out >= 100000` `Q6_K` output heads by skipping packing (**−398 MiB VRAM**, `+253` Flash-Next cache slots `8,941 → 9,194`) and routing to Wave32 DPP `rdna_q6k_mmvq` (`0.81 → 0.55 ms` = **`758 GB/s`**, **80.6%** of `940.3 GB/s` RO VRAM BW), while keeping small 40K MTP `T=1` draft heads packed.
- **Verified `gfx1100` defaults (`engine/include/strata/core/gfx11_extra.hpp`):** `q4_lite` enables `STRATA_ATTN_PRE75=1`, `STRATA_DF_PLE=1`, `STRATA_PF_LEAN_ISSUE=1`, `STRATA_NH_IQD=1`, `STRATA_ONE_TOKEN_COMMIT=1`; `flash_next` sets `STRATA_ATTN_LANECELL=0`, `STRATA_QFUSE_HC_LOCAL=0`, `STRATA_PF_HCDOWN=1`.
- **`STRATA_IQ_NT=2` + `STRATA_DF2_NT=1` (`engine/src/kernels/cuda/iq_kernels.cu`, `dflash2.cu`, `q4_lite` default):** replaces `get_int_b2` 16-bit pair reads with unaligned 32/64-bit `__builtin_nontemporal_load` across `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` (`16, 17, 18, 21, 22`), reuses `iq2_swar_neg` on `IQ3_S`/`IQ3_XXS` (halving staged `sgrid` LDS `1024 → 512` and `512 → 256` and eliminating bank-conflicted sign-mask LDS reads), and applies 128-bit non-temporal weight loads to `gemm_rows_kernel<4, 1, 8>` (DFlash2 Q8, `1.15 → 1.12 ms`). Lifts Qwen4-35B **+2.0–2.3%** (`295.1 → 301.7` direct, `292.9 → 299.7` DFlash2 `<think>`, `284.5 → 290.2` MTP direct, `301.7 → 308.1` MTP `<think>`) with **24/24 prompts bit-exact** (scoped strictly to `STRATA_Q4_OPT`; kept off on partial-residency Flash-Next 125B where `kitems=80` / `Q4_0` DFlash2 regressed `−0.44%` / `−0.07%`).
- **Decode BW audit (`Qwen4-35B`):** verified true RO VRAM ceiling is **`940.3 GB/s`** non-temporal / **`919–923 GB/s`** cached on 4 GiB random reads (`1,536` blocks; earlier `781.5 GB/s` was a `6,144`-block grid artifact). With `IQ_NT=2` + `DF2_NT=1`, MoE hits drop `~1.90 → ~1.73 ms` (`~774 GB/s` = `82.3%` BW), `lm_head` hits `758 GB/s` (`80.6%` BW; `896.7 GB/s` = `95.4%` at `NC=1` in isolation), and DFlash2 Q8 hits `518 GB/s` (`1.12 ms` = `55.1%` BW); remaining decode gap is dominated by the fixed launch/barrier latency floor across tiny `hc`/`router` kernels (`327 W` stock TDP / `2000 MHz` `fclk`).
- **Quality gates vs untouched `v0.2.29` baseline:** Qwen4-35B `12/12` top-1, mean KLD `0.0047 / 0.0053 / 0.0012` (short / 4K / 16K), PPL `5.111 → 5.059` (`−1.02%`); Flash-Next `12/12` top-1, mean KLD `0.0024 / 0.0053 / 0.0007`, PPL `5.352 → 5.304` (`−0.90%`).

### Sync to upstream v0.2.27 (5 December 2026)

`terminal/tools/strata_bench.py --long`, 3 alternating rounds, medians (each round the median of 3 runs per test). Upstream `v0.2.27` (`f73230db`, out-of-the-box `gfx1100` defaults including WMMA/FP16 prompt & fast-decode switches) against this fork synced to `v0.2.27` (parity build, `IQ3_S` and `EXL3 2.68` packs):

| Test | Upstream v0.2.27 (IQ3_S) | Synced Fork (IQ3_S) | vs Upstream | Synced Fork (EXL3 2.68) | EXL3 vs Upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short chat, writes answers | 89.6 tokens/s | **111.3 tokens/s** | **+24.2%** | **114.5 tokens/s** | **+27.8%** |
| Short chat, first token | 0.40 s | **0.29 s** | **-27.5%** | 0.46 s | +15.0% |
| 4K prompt, reads | 1,844.5 tokens/s | **2,174.8 tokens/s** | **+17.9%** | 1,815.2 tokens/s | -1.6% |
| 16K prompt, reads | 3,421.5 tokens/s | **3,572.7 tokens/s** | **+4.4%** | 2,649.4 tokens/s | -22.6% |
| 32K prompt, reads | 3,754.3 tokens/s | 3,703.0 tokens/s | -1.4% | 2,871.7 tokens/s | -23.5% |
| Agent session, first token per turn | 1.70 s | **1.44 s** | **-15.3%** | 2.07 s | +21.8% |
| Agent session, writes answers | 100.2 tokens/s | **112.2 tokens/s** | **+12.0%** | **113.7 tokens/s** | **+13.5%** |

Every round of the synced fork (`IQ3_S`) beat every round of upstream in 6 of 7 rows. Report: [docs/bench-results/2026-12-05-...-0.2.27](bench-results/2026-12-05-community-rx-7900-xtx-gfx1100-0.2.27/).

Two merge bugs were caught and fixed during verification:
- `STRATA_PF_COPY2=1` alternated H2D expert copies across `m.copy` and `m.copy2`, while `v0.2.27`'s batched `flush` and `fz_staged` paths only waited on the last slot's event (assuming a single in-order stream), causing non-deterministic reads on the unsynchronized stream; fixed in `engine/src/prefill/prefill.cpp` to wait on the latest slot of each stream parity (and disabling dual-stream copy when `sparse_copied` is active).
- `v0.2.27`'s new fused `native_gu_swiglu_kernel` in `engine/src/kernels/cuda/iq_kernels.cu` hardcoded `__expf(-gg)` instead of `STRATA_SWIGLU_EXP(-gg)`, fixed so `-DSTRATA_SWIGLU_SEXP` covers all GPU expert SwiGLU paths.

Verified after fixes: 8/8 identical outputs with full fork flags at `cache=2000`, bit-exact `STRATA_CPU_PARITY=1` placement invariance across `cache=8000 / 2000 / 500` slots on `IQ3_S`, and bit-exact match of `EXL3 2.68` across `cache=8000 / 2000` and against the pre-sync `7c5de68d` binary.

### Qwen4-35B-A3B (`q4_lite`, UD-IQ4_XS) on RX 7900 XTX (5 December 2026)

All 10,240 experts fit in VRAM (`16.25 GiB`, zero-doorbell HIP graph) alongside the in-file `blk.40` MTP draft layer. `terminal/tools/strata_bench.py --long`, 3 alternating rounds (Round 2 reversed), medians (stock 327 W TDP):

| Test | Upstream v0.2.27 `q4_lite` (`--spec 2`) | Optimized Engine (`--spec 2`, same CLI) | Engine vs Base | Optimized Full (`--spec 5`, `IQ4_NL` MTP, 40K `draft_vocab_en.bin`, `--mtp-q4 all`, `STRATA_SPEC_CUM=0.5`, 128K VRAM KV) | Full vs Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short chat, writes answers | 127.4 tokens/s | **201.2 tokens/s** (peak 226.8) | **+57.9%** | **205.3 tokens/s** (peak **292.3**) | **+61.1%** |
| Short chat, first token | 0.24 s | **0.15 s** | **-37.5%** | **0.12 s** | **-50.0%** |
| 4K prompt, reads | 2,765.5 tokens/s (1.47 s) | **5,904.8 tokens/s** (0.69 s) | **+113.5%** | **6,070.7 tokens/s** (0.67 s) | **+119.5%** |
| 16K prompt, reads | 3,999.8 tokens/s (4.03 s) | **6,285.2 tokens/s** (2.57 s) | **+57.1%** | **6,384.4 tokens/s** (2.53 s) | **+59.6%** |
| 32K prompt, reads | 4,293.6 tokens/s (7.49 s) | **6,185.9 tokens/s** (5.20 s) | **+44.1%** | **6,305.6 tokens/s** (5.10 s) | **+46.9%** |
| Agent session, first token per turn | 1.59 s | **0.56 s** | **-64.8%** | **0.53 s** | **-66.7%** |
| Agent session, writes answers | 118.9 tokens/s | **203.7 tokens/s** | **+71.3%** | **212.4 tokens/s** (peak 241.1) | **+78.6%** |

On a fixed 6-prompt 256-token decode panel (`--prompt-cache 0`, noise-controlled Control→Candidate→Control ablation, measured hardware VRAM read ceiling 781.5 GB/s), sustained decode reaches **240.1 tokens/s** median (peak **254.9 tokens/s**, `8.74 ms/window = 7.71 ms verify + 1.02 ms draft`, `2.11 tok/win`, ~54–64% of theoretical hardware roofline). Opt-in `STRATA_GDN_CHUNKED=1` raises 16K prefill another +8.2% to **6,937 tokens/s** (kept opt-in to keep short-prompt full-vocab KL below 0.016).

What changed for `q4_lite` on HIP (`gfx1100`):
- **Ported `STRATA_Q4_OPT` to HIP** (`engine/cmake/strata_geometry.cmake`, `engine/src/kernels/cuda/verify_kernels.cu`): enabled `STRATA_Q4_OPT=1` on HIP `q4_lite` builds and ported `route_and_plan_256x8` and `resident_plan_warp_kernel` to RDNA3 wave32 using a branchless 8/10-bit `__ballot` match helper replacing CUDA's `__match_any_sync` (guarded by `hipDeviceAttributeWarpSize == 32`). Cuts router (`1.18 -> 0.60 ms/win`) and plan+bell (`0.25 -> 0.09 ms/win`) and unlocks `n==1` `STRATA_LFUSE`.
- **Wave32 warp-per-row `uint4` BF16 router GEMV** (`engine/src/kernels/cuda/native_bf16.cu`): added `bf16_f32_mmvf_w32_kernel` for `n_in == 2048`, `NT = 1..8` (0 LDS, 0 `__syncthreads()`, coalesced 128-bit `uint4` weights + `float4` activations, `s26ts::tsum` DPP reduction, `STRATA_BF16_W32=0` disables), eliminating barrier overhead and fixing `--spec 5` shared-gate unfusion (`+0.92%` C-X-C).
- **Fixed `STRATA_ATTN_LANECELL=1` VGPR spilling on `q4_lite`** (`engine/include/strata/core/gfx11_extra.hpp`): with `STRATA_KV_FP8=1` compiled into non-Flash-Next geometries, `attn_chunk_kernel<1, true>` spilled 584 VGPRs (2,060 B scratch/thread) on `gfx1100`, stalling QSA attention (`1.82 -> 0.41 ms`) and scores+topk (`1.09 -> 0.12 ms`). Disabled `STRATA_ATTN_LANECELL` and `STRATA_MMVF_ROWS` defaults on `STRATA_Q4_OPT` builds and enabled `STRATA_EXP_MODE=8`, `STRATA_MMVQ_IL_PLAIN=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_Q8_PFS=0`, `STRATA_GR_Q8_DOWN_MODE=1`, and `STRATA_PF_HCDOWN=1`.
- **16-chunk HC `down` + 128-block `G=2` HC `up`** (`engine/src/kernels/cuda/fused_gr.cu`, `engine/include/strata/core/gfx11_extra.hpp`): set `q8_chunk_cols(2048) = 512` (16 chunks / 144 blocks on 96 CUs, −20% HC down), switched `q4_lite` HC `up` to `STRATA_QFUSE_HC_LOCAL=0` (`gr_up_q8_wide_kernel`, 128 blocks across all 96 CUs instead of 64-block `q32` leaving 32 CUs idle, `+2.06%` bit-exact), and added 2-row load grouping (`STRATA_GRUP_WIDE_G=2` + `Q8_UPS` sizing, `+0.18%` bit-exact).
- **Linux ROCm HSA multi-stream overlap + MES queue priming + shared-expert Q8_1 reuse** (`engine/include/strata/core/gfx11_extra.hpp`, `engine/src/program/generate.cpp`, `engine/src/core/verify.cpp`): on Linux (`!windows`), enabled `STRATA_SH_STREAM=1` (`+3.37%`) and `STRATA_SIDE_MIXER=2` (`+4.74%`, combined `+8.3%` bit-exact), extended `prime_hw_queues` `"nn"` to discrete RDNA3 Linux (eliminating ~1-in-4 bimodal MES compute-pipe slow starts, locking 6/6 fresh starts to `7.62 ± 0.01 ms`), and reused `nat_xq_` from `q8_ffn` on `sh_cs_` when `!had_gu` (`STRATA_SH_QDEDUP`, eliminating 40 redundant quantizes/window, `+0.21%` bit-exact).
- **Wired `T_Q4_K` down into FP16 WMMA prefill** (`engine/src/prefill/moe_fused_iq.cu`): `native_h11p_kernel` already decoded `T_Q4_K` with `KQD256`, so wiring `T_Q4_K` (`D_ROWS_K % 256 == 0`) into `d_covered_on`, `h11p_takes_pair`, and `STRATA_NH_D` moved all 40 Qwen4 layers off the FP16 dequant+GEMM fallback (`823 -> 134 ms` at 4K, 6.1x faster). Combined with `STRATA_PF_HCDOWN=1` (`247 -> 31 ms` HC read, 8x faster), 4K prefill more than doubled.
- **Vectorized `float4` gated MoE combine** (`engine/src/kernels/cuda/native_moe.cu`): added `combine_kU_vec4_hits_gated` with exact `ZADD` + `GATED` FP contraction semantics.

Quality & correctness verification (against untouched upstream `v0.2.27` `base-mtp2`):
- **Teacher-forced perplexity** (1,536 real continuation tokens across 256+512 docs, 4K+512 code, 16K+512 code): `3.1395 -> 3.1399` (**+0.012%**, 95% CI `[-0.788%, +0.819%]`), top-1 match **96.94%**, mean top-64 KL **0.00824**.
- **Full-vocab (248,320) first-token KLD** (12 fresh prompts): short **0.0135**, 4K **0.0058**, 16K **0.00017**, **12/12 (100%)** top-1 exact match.
- **64K needle-in-a-haystack retrieval** (two passkeys at 50% and 95% depth): **PASS / PASS** (64,000 tokens prefilled in 10.01 s at 6,395 tok/s; decoded at 235.0 tok/s).
- **Determinism:** bit-exact match across single-stream vs `SH_STREAM=1 + SIDE_MIXER=2` (all trials identical MD5 token hash) and bit-exact baseline match with `STRATA_Q4_OPT=0`.

#### Qwen4-35B-A3B DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) on RX 7900 XTX

Ported Strata's DFlash2 engine and kernels on top of the Sybil `q4_lite` optimizations to run **`RadixArk/Qwen4-35B-A3B-Dflash2`** (5 layers, `hidden=2048`, `16` Q heads / `2` KV heads = GQA 8, `inter=6144`, `taps=[19,23,27,31,35]`, `block_size=8`, packed via `terminal/tools/dflash2_pack.py` into Q8_0 539 MB or Q4_0 223 MB DF2P v1 packs):

- **Generalized DFlash2 attention & geometry** (`engine/include/strata/kernels/dflash2.hpp`, `engine/src/kernels/cuda/dflash2.cu`, `engine/include/strata/core/dflash2.hpp`, `engine/src/core/dflash2.cpp`): lifted the Flash-Next-only shape gate (`N=2560, NH=32, NKV=8`) to support Qwen4 (`N=2048, NH=16, NKV=2`) and any `(nh, nkv)` with `nh % 4 == 0` and `(nh / nkv) % 4 == 0`. `attn_part_wmma_gfx11_kernel`, `attn_part_tc_kernel`, `attn_part_kernel`, and `attn_merge_kernel` tile `nh / 4` 4-head query blocks (preserving exact 32-query tiles and Flash-Next bit-identity). Parameterized `dyn_stride = 4 * (N_ / group_)` (`512` vs `640`), `part_` sizing, and `N_`-byte ring-log rows (`dflash2_ring_test` passes all rewind/parked/CoW/eviction assertions bitwise on both Q8 and Q4 packs).
- **Fixed missing prefill `--draft-tap block-input` capture** (`engine/include/strata/prefill/prefill.hpp`, `engine/src/prefill/prefill.cpp`, `engine/src/program/generate.cpp`): `verify.cpp` already tapped `mixed` at `layer + 1` via `core/tap_plan.hpp`, while `Prefill` only captured `output` taps (`m.R` stream mean). Wired `block-input` into both chunked (`run_impl`) and layer-major (`run_layer_major`) prefill; tap-offset ablation confirmed exact alignment at `[20,24,28,32,36]` (**5.35 tok/win, 400.6 tok/s** on Python completion vs `3.27` at `-1`, `2.96` at `+1`, and `3.64` on `output`).
- **`gfx11` Q8_0 DFlash2 GEMM Wave32 auto-tuning** (`engine/src/kernels/cuda/dflash2.cu`): added `gfx11` selection of variant 20 (`W=4, R=1, U=8`, bitwise identical) in `df2_gemm`, speeding up Q8 `gate+up` by 30% (`75.8 -> 53.3 us`, 784 GB/s), `down` by 14%, `kv` by 21%, and `fc` by 8%, dropping graph draft time from `1.24 -> 1.20 ms/round`.

Head-to-head against our Sybil-optimized MTP (`opt-sybil-best`, `IQ4_NL` MTP + 40K `draft_vocab_en.bin`, same `build-q4-hip/strata` binary, 40K `draft_vocab_en.bin` draft head, `dflash2-qwen4-q8.pack`, `--draft-tap block-input --draft-fallback none`):

| Benchmark | Sybil MTP (`opt-sybil-best`) | DFlash2 Q8 (`--spec 6 --draft-conf 0.2`) | DFlash2 Q8 (`--spec 8 --draft-conf 0.25`) | DFlash2 Q8 (`--spec 8 --draft-conf 0.35`) |
| --- | ---: | ---: | ---: | ---: |
| 6-prompt greedy panel (C-X-C median) | 241.2 tok/s (`2.11 tok/w`) | **270.4 tok/s (+12.1%, 6/6 faster)** (`2.86 tok/w`) | **265.6 tok/s (+10.2%)** (`2.76 tok/w`) | — |
| Short chat decode (3-round sampled med / peak) | **212.1** / 291.3 tok/s | 201.8 / **414.4 tok/s** | 208.9 / **392.6 tok/s** | 206.6 / **379.9 tok/s** (`conf=0.55`: **435.0**) |
| Agent decode (3-round sampled med / TTFT) | 216.7 tok/s (0.54 s) | 205.1 tok/s (0.55 s) | 215.4 tok/s (0.55 s) | **217.7 tok/s (0.54 s)** |
| 4K / 16K / 32K prompt prefill | 6,024 / 6,367 / 6,297 tok/s | 5,980 / **6,401 / 6,352 tok/s** | 5,979 / **6,397 / 6,358 tok/s** | 5,963 / **6,421 / 6,372 tok/s** |
| 64K needle retrieval (50% & 95% depth) | PASS / PASS (6,395 pf / 235.0 dec) | **PASS / PASS (6,455 pf / 352.7 dec, 26/29 acc)** | — | — |
| Free VRAM (100% experts GPU-resident) | 1,660 MiB | **1,704 MiB** (Q4 pack: **2,006 MiB**) | **1,704 MiB** | **1,704 MiB** |

Verification: `STRATA_DFLASH_WMMA=1` vs `0` (FP32 attention) matches bit-for-bit on tokens and `tok/win`; greedy `temperature=0` matches pure `T=1` decoding for 49 consecutive tokens on `code_py` and 19 on `math_proof` with 0 loops; `dflash2_ring_test` passes all 4 scenarios bitwise on both Q8 and Q4 packs.

#### Sync to upstream v0.2.28 (`f60fcb314`, engine `0.1.75.0`) + Qwen4-35B-A3B Loop Transformer (`Qwen4-35B-A3B-Loop.safetensors`)

Merged upstream `v0.2.28` (`221` commits: `STRATA_GR_DOWN_RPW`, `STRATA_GU_NT512`, `q4_lite` PLE residency accounting, `strata-q4-lite` HIP int8 WMMA prefill & single-stream graphs, and Qwen4 Loop Transformer UI/CLI plumbing) cleanly into the fork and enabled Qwen4-35B-A3B Loop Transformer (`strata_dual_coda_loop_v1`, 147 MB `Qwen4-35B-A3B-Loop.safetensors`) on AMD HIP GGUF:

- **Enabled `("gguf", "hip"): True` in Control & App UI** (`terminal/strata_control/qwen4_family.py`, `app/host/server/qwen4.mjs`, `app/host/src/lib/qwen4.ts` + 145 passing Python unit tests): unlocks `strata launch --loop on` and the UI Loop toggle on AMD HIP GGUF builds.
- **HIP graph-safe Loop LoRA threshold** (`engine/src/kernels/cuda/loop_adapter.cu`): raised `kCublasMinTok` from `8` to `17` on `__HIPCC__` so verify windows up to `n <= 16` (`--spec 8..15`) stay on zero-alloc custom kernels during `hipStreamBeginCapture` without triggering lazy hipBLAS/Tensile loading.
- **`dual_coda` `STRATA_SIDE_MIXER=2` preservation** (`engine/src/core/verify.cpp`): `strata_dual_coda_loop_v1` attaches LoRAs only to block outputs (`kAttn` / `kMlp`) after `side_`/`side2_` branches join `cs`, so keeping `side_mixer_mode` active for `dual_coda` speeds up `T=2` decode by **+3.5%** plain (`97.2 -> 100.6 tok/s`) and **+6.9%** with DFlash2 (`216.4 -> 231.2 tok/s`) with **100% bit-exact** tokens.
- **Loop-aware `block-input` tap guard** (`engine/src/core/verify.cpp`): guarded `tap_block_` capture with `loop_tap_pass(stp, loop_adapter(), bypass_loaded_)` matching `prefill.cpp` and output taps.

Benchmarked on RX 7900 XTX (`build-q4-hip/strata 0.1.75.0`, stock 327 W TDP, `10240/10240` experts VRAM-resident; `--vram-reserve-mib 512` for Loop configs):

| Config (Synced `v0.2.28`) | `strata_bench` Chat (peak) | `strata_bench` Agent (TTFT) | 6-Prompt Greedy (`<think>`) | `T=1` Bypass | 4K / 16K / 32K Prefill | Free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fork + MTP (`--spec 5`)** | **214.8** (287.9) | **220.6** (0.53 s) | 241.8 (255.3) | — | **6,016 / 6,379 / 6,299** | 1,660 MiB |
| **Fork + DFlash2 Q8 (`--spec 6`)** | 210.3 (**416.5**) | 209.5 (0.55 s) | **270.7** (**310.9**) | — | 5,934 / **6,388 / 6,354** | 1,672 MiB |
| **Loop (`T=2`) Plain** | 90.4 (94.5) | 90.9 (0.91 s) | 91.1 (99.1) | 148.5 | 3,482 / 3,660 / 3,617 | 1,586 MiB |
| **Loop (`T=2`) + MTP (`--spec 5`)** | **139.8** (191.1) | 140.2 (0.91 s) | 156.3 (161.5) | 249.0 | 3,495 / 3,632 / 3,593 | 832 MiB |
| **Loop (`T=2`) + DFlash2 Q8 (`--spec 6`)** | 139.0 (**267.5**) | **142.3** (0.92 s) | 163.8 (**214.4**) | **296.1** | 3,432 / 3,644 / 3,614 | 822 MiB |
| **Loop (`T=2`) + DFlash2 Q4 (`--spec 6`)** | — | — | **165.8** (201.0) | 287.7 | 3,386 / 3,673 / — | **1,146 MiB** |

Verification on `v0.2.28`: `loop_passes=1` bypass matches stock single-pass decode bit-for-bit (`128/128` exact tokens); `dual_coda` `STRATA_SIDE_MIXER=2` vs `0` matches bit-for-bit (`200/200` exact tokens); 64K needle retrieval passes **PASS/PASS** on both `v0.2.28` DFlash2 Q8 (`6,460 tok/s` prefill, `333.3 tok/s` decode, `26/31` accepted) and `v0.2.28` Loop (`T=2`) + DFlash2 Q8 (`3,673 tok/s` prefill, `225.7 tok/s` decode, `26/32` accepted); 0 loops across all 48 greedy generations.

##### Loop Transformer Quality & Thinking-Efficiency Evaluation

Evaluated Stock (`loop_passes=1`) vs Loop (`loop_passes=2`, `Qwen4-35B-A3B-Loop.safetensors`) inside a single `build-q4-hip/strata` process (`10240/10240` experts resident, DFlash2 Q8, `--prompt-cache 0`, official Qwen4 effort template with `<think>=248068`, `</think>=248069`):

1. **Teacher-forced perplexity (`1,964` tokens):**
   - Plain docs + C++/CUDA code (1,536 tokens, no `<think>`): `2.7230 -> 2.7260` (`+0.11%`, neutral).
   - `<think>...</think>` reasoning trace (428 tokens): **`1.5201 -> 1.5083` (`-0.78%`)** — improved both inside `<think>` (`-0.78%`) and after `</think>` (`-0.77%`).
2. **30-problem hard suite (10 competition math, 10 logic/deduction/VM-trace/Bayesian/game-theory, 10 executed Python algorithmic coding tests; greedy `temperature=0`, `max_tokens=4096` low / `6144` high):**

| Arm | Total | Math | Logic | Code | Truncated | Median Think | Avg Think | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_low` | 21/30 (70.0%) | 7/10 | **9/10** | 5/10 | 4 | 1,026 tok | 1,378 tok | **148.3 s** |
| `loop_low` | **22/30 (73.3%)** | **9/10** | 8/10 | 5/10 | 4 | **896 tok** (`-12.7%`) | **1,352 tok** | 218.9 s |
| `stock_high` | **23/30 (76.7%)** | **9/10** | **9/10** | 5/10 | 4 | 1,848 tok | **2,272 tok** | 243.1 s |
| `loop_high` | 21/30 (70.0%) | 6/10 | **9/10** | **6/10** | 5 | **1,398 tok** (`-24.4%`) | 2,391 tok | 379.8 s |

3. **3-seed sampled `pass@1` (`temperature=0.6, top_p=0.95`, 36 paired trials on the 12 discriminating problems, `effort=low`):**
   - `stock_low`: `22/36` (`61.1%`, Math `13/15`, Logic `0/6`, Code `9/15`), avg think `1,510` tok (Math `1,873` tok), wall `203.5 s`.
   - `loop_low`: **`24/36` (`66.7%`, `+5.6 pp`)** (Math **`14/15`**, Logic **`1/6`**, Code `9/15`), avg think **`1,382` tok (`-8.4%`)** (Math **`1,453` tok, `-22.4%`**, fewer on 5/5 math problems), wall `287.2 s`. Majority-of-3 was `Stock 8/12` vs `Loop 7/12`.

Conclusion: Loop stays **off by default** (`DEFAULT_LOOP = False`, opt-in via `--loop on` / `--loop-adapter`). Stock (`T=1`) + DFlash2 at `effort=high` gives the strongest quality-per-second overall; opt into Loop (`T=2`) when you want higher `effort=low` reasoning accuracy with shorter chains of thought (ideally paired with `"loop_direct_t1": true` so non-thinking turns bypass to `296 tok/s`).

### Earlier v0.2.4.1 comparison (24 October 2026)

`tools/strata_bench.py --long`, same day (24 October), 3 alternating rounds, medians (each round itself the median of
3 runs per test). Upstream v0.2.4.1 (`8183c6b6`, engine 0.1.49.1; its defaults, every output-changing switch off)
against this fork merged with v0.2.4.1 (parts 1-6 with the parity build, `STRATA_MTP_HIP_PRIO=1`, engine `8928808b`):

| Test | Upstream v0.2.4.1 `8183c6b6` | This fork | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 82.6 tokens/s | 97.5 tokens/s | **+18%** |
| Short chat, first token | 1.20 s | 0.84 s | **-30%** |
| 4K prompt, reads | 1,021 tokens/s | 1,365 tokens/s | **+34%** |
| 16K prompt, reads | 1,341 tokens/s | 1,868 tokens/s | **+39%** |
| 32K prompt, reads | 1,359 tokens/s | 1,928 tokens/s | **+42%** |
| Agent session, first token per turn | 3.98 s | 2.99 s | **-25%** |
| Agent session, writes answers | 90.3 tokens/s | 95.3 tokens/s | +5.5% |

Every round of the fork beat every round of upstream in every row but the last, where the rounds overlap (fork
91.5-102.9, upstream 89.4-93.3 tokens/s). Both engines measured 5-7% below the 14 October runs on this PC (the machine,
not the code: upstream lost the same share), so across dates compare the percentages. Report:
[docs/bench-results/2026-10-24-...-0.2.4](bench-results/2026-10-24-community-rx-7900-xtx-gfx1100-0.2.4/).
Merging v0.2.4.1 (1,836 upstream commits) changed none of this fork's output: kl.py over 2,557 positions after 16K,
16K and 64K prompts gives the same top token everywhere, mean KL 0.0000, perplexity 4.447 = 4.447 against the
0.1.44.1-based engine `d4b184ee`. A fresh 32K prompt with exact 32K chunks gives the 8K-chunk run's residual stream
bit for bit at every half layer (`STRATA_PF_LAYER_DUMP`); that check found and fixed one merge bug (`8928808b`:
upstream's new chunk-size variable shadowed a row width in `STRATA_PF_PIECE`'s checkpoint split, and 32K prompts with a
checkpoint inside went non-finite).

The previous comparison, against upstream 0.1.44.1 (14 October, engine `d4b184ee`):

| Test | Upstream 0.1.44.1 `296b59d2` | This fork | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 88.8 tokens/s | 105.0 tokens/s | **+18%** |
| Short chat, first token | 1.12 s | 0.82 s | **-27%** |
| 4K prompt, reads | 1,081 tokens/s | 1,443 tokens/s | **+33%** |
| 16K prompt, reads | 1,397 tokens/s | 1,921 tokens/s | **+37%** |
| 32K prompt, reads | 1,406 tokens/s | 1,990 tokens/s | **+42%** |
| Agent session, first token per turn | 3.88 s | 2.93 s | **-24%** |
| Agent session, writes answers | 96.4 tokens/s | 102.5 tokens/s | **+6%** |

Reports:
[docs/bench-results/2026-10-14-...-0.1.44-cum](bench-results/2026-10-14-community-rx-7900-xtx-gfx1100-0.1.44-cum/); the
same comparison before part 6 (short chat +10%, agent sessions +2%):
[2026-10-14-...-0.1.44](bench-results/2026-10-14-community-rx-7900-xtx-gfx1100-0.1.44/).
Merging 0.1.44.1 changed none of this fork's output (kl.py: 2,557 positions identical, perplexity 4.447 = 4.447, with
8K and with exact 32K chunks), and decode did not get slower: with the same drafts on both engines (5 paired rounds,
3,580 windows, every reply identical) the merged engine takes 30.49 ms a window against 30.75 before it. Regular
benchmark runs differ by a few percent in decode because the drafts follow measured timings. Upstream's agent decode improved in 0.1.44 and is now close to this fork's; its new
default STRATA_COMMIT_BATCH measured neutral here (=0: the same within noise).

The earlier comparison, against upstream main `a0116b27` (13 October, strict config, before parts 4 and 5):

| Test | Upstream main `a0116b27` | This branch | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 86.8 tokens/s | 95.8 tokens/s | **+10%** |
| Short chat, first token | 1.12 s | 0.83 s | **-26%** |
| 4K prompt, reads | 1,069 tokens/s | 1,427 tokens/s | **+34%** |
| 16K prompt, reads | 1,381 tokens/s | 1,827 tokens/s | **+32%** |
| 32K prompt, reads | 1,421 tokens/s | 1,844 tokens/s | **+30%** |
| Agent session, first token per turn | 3.90 s | 2.92 s | **-25%** |
| Agent session, writes answers | 96.6 tokens/s | 107.0 tokens/s | **+11%** |

Reports: [upstream and PR #2231](bench-results/2026-10-13-community-rx-7900-xtx-gfx1100-exact-speedups/),
[PR #2231 and this branch](bench-results/2026-10-13-community-rx-7900-xtx-gfx1100-gu-exact/). In the prompt and
first-token rows every round of this branch beat every round of the engine it was compared with; decode moves a few
percent between runs (the drafts follow measured timings), so read its rows as approximate.

The config is a strict one: every switch that changes the output (even slightly) is off, including upstream's own opt-in
ones (`STRATA_HC_Q8`, `STRATA_PF_GEMM`, `STRATA_PF_FUSED`, WMMA prompt attention). With those on, both engines are
faster and no longer identical to each other.

## What is in it

### 1. Decode and prompt-path kernels (from PR #2231, withdrawn)

[Niko1221/Strata#2231](https://github.com/Niko1221/Strata/pull/2231): launch shapes of latency-bound kernels (router,
GDN norm, hyper-connection up, QSA top-k, the drafter's row select), DPP lane exchanges, the multi-block argmax on HIP,
the PCIe experts' landed flag written by the copy stream, the adaptive tier's copies over both DMA engines, warp
dequant of Q6_K / IQ4_XS. On by default, each with an `=0` switch; plus opt-ins listed below.

### 2. The experts' gate/up product, exact and fast (`STRATA_PF_GU_EXACT=1`)

In a prompt about half the GPU time is the routed experts' gate/up product (FP16 x FP16 -> FP32, 1280 x 2560 per
expert). It has no hipBLASLt tuning, so it falls back to rocBLAS's generic Tensile kernels, which do not use the matrix
cores and reach 6-13 TFLOPS on this card. Any faster kernel adds the products in another order, which changes the
output a little (that is why `STRATA_PF_GEMM` moves perplexity from 4.447 to 4.508).

This branch reproduces rocBLAS's order instead. Read from its kernels and checked bit for bit:

- **65 tokens or more per expert** (`MT64x32x8`, GSU 1): each output is one fused-multiply-add chain over the 2,560
  inputs, starting at input `((n / 64) % 16) * 128` (Tensile's StaggerU) and wrapping around.
- **2 to 64 tokens** (`MT128x32x16`, GSU 3): the inputs are split three ways in interleaved steps of 16 (split `g`
  takes steps `g, g+3, g+6, ...`), each split is one chain starting at its step `((n / 128) % 4) * 8`, and the result
  is `(p0 + p1) + p2`.
- **1 token** is a GEMV and stays on rocBLAS.

With the order fixed, the work is free to run faster:

- The prompt path collects 16 experts and computes them together (`src/prefill/gu_exact.cu`).
- From 65 tokens the products run on a **Tensile-generated kernel** (`src/prefill/gu_tensile_gfx1100.s`). Tensile
  tuned everything except the parameters that define the order (MacroTile0 64, GlobalSplitU 1, InnerUnroll 1,
  StaggerU 32 / 256 bytes / mapping 0, no matrix instructions). The chosen kernel, MT64x128x32, reaches 26.5 TFLOPS at
  512 tokens and 28.7 at 1,024 (rocBLAS's fallback: 12.9 / 13.1), about what rocBLAS's own tuned FP32 GEMM does on
  this card. One launch per expert, spread over 8 streams: about 24 TFLOPS on a typical group.

How it was checked:

- Offline against `hipblasGemmEx`: every token count 2..4,096 and every 37th to 16,384 for gu_exact's own kernels;
  for the Tensile kernel 748 token counts through its own client (65 to ~3,300) and 656 through this launcher (65 to
  4,100), with a negative control that must differ (it does).
- At every start: the grouped kernels against the engine's own `Gemm::f16` call at 25 token counts, bit for bit. A
  difference, a different GEMM path or another GPU turns the feature off and says so in the log.
- In the engine: kl.py (2,557 positions after 16K / 16K / 64K prompt reads) identical log-probabilities and perplexity, 100% same top token; the
  session-state fingerprint after short prompts identical.

### 3. Deterministic decode: the same tokens whatever the drafter does (`STRATA_IQ_MT_MIN=1`)

Strata verifies the drafter's guesses in windows of 1-8 tokens, and the window a token lands in follows the drafts, which
follow measured timings. Without this switch a token's logits depend on its window: reading the same text through windows
of 2, 3 or 4 tokens instead of 1 gives slightly different log-probabilities, so the same prompt can give a slightly different reply from run to run. The cause on this card is the CPU expert rows, which were grouped by window.

Upstream's `STRATA_IQ_MT_MIN=1` computes every CPU row independently of the window. With it, teacher-forced reading
through windows of **1, 2, 3, 4, 5, 6 and 8 tokens gives byte-identical log-probabilities** (2,557 positions, the same perplexity,
the same 36 GDN layer states), so every token is exactly what one-token-at-a-time decoding would give: the reply no
longer depends on the drafts or on timing. It can still change when the expert placement changes (how many experts fit
in VRAM, which other programs' VRAM use can shift by a few slots), because an expert computed on the CPU differs from the
GPU's result in the last bits; for the same placement it is the same (part 4 removes that difference too). Checked with the debug knob `STRATA_READ_WINDOW=N` (read through windows of at most N tokens) and
`kl.py`; end to end, a 2,425-token file rewrite returned byte-identical replies under four draft policies.

That makes the draft policy a pure speed setting. On rewrite turns (the model returns a file with small edits):

| Draft policy (all with `STRATA_IQ_MT_MIN=1`) | Decode, 2,425-token rewrite |
| --- | ---: |
| `--spec-min-p 0.70`, no lookup | 134 tokens/s (median of 3) |
| `--spec-min-p 0.5 --lookup-chain 3` | 145 tokens/s (median of 3), same bytes |

The MTP drafter's own depth is a speed setting too now. With `--spec 4` it stops at 3 guesses although its acceptance is
still ~85-90% there; with `--spec 6` acceptance stays ~80% down to the fifth guess. Two alternating rounds of thinking-on
questions, a coding task and a rewrite (slots pinned): `--spec 6` was fastest in every request, about +5-20% over
`--spec 4` (thinking turns most), for ~6 MiB of VRAM; `--spec 8` drafts too deep, and `--spec-min-p` 0.4 / 0.3 did not
beat 0.5. Ordinary chat and agent turns gain nothing from the lookup chain; `STRATA_IQ_MT_MIN` itself costs 0-5% there.
The reference this matches is one-token decoding, not the engine without the switch (whose replies follow the drafts).

### 4. The same output whatever the expert placement (`STRATA_CPU_PARITY=1`, build with `-DSTRATA_SWIGLU_SEXP`)

Each routed expert runs either on the GPU (from VRAM or over PCIe) or on the CPU, and today the two give results that
differ in the last bits. So the reply depends on the placement: how many expert slots fit in VRAM (other programs' VRAM
use moves it by a few slots), the adaptive tier's swaps, and VRAM-saving options such as `--kv-resident`. On the same
engine, moving 50 / 200 slots moves perplexity from 4.425 to 4.461 / 4.419.

This part makes the CPU compute exactly what the GPU computes:

- **A portable exponential in the GPU SwiGLU** (`include/strata/kernels/sexp.hpp`, selected at build time with
  `-DSTRATA_SWIGLU_SEXP`): a Cody-Waite `exp` from `fma` / `rint` / `ldexp` only, at most 0.94 ulp (`__expf` on
  gfx1100: up to 64 ulp). `g / (1 + sexp(-g))` gives the same bits on the host and on the GPU for all 2^32 inputs.
- **A CPU replica of the GPU expert arithmetic** (`src/kernels/cpu/replica_avx512.cpp`, AVX-512 VNNI): the same q8_1
  activations, each part's integer dot and scale step, `(dw * d8) * sumi` accumulated by FMA (the GPU contracts it) in
  the GPU's lane and butterfly order, for every format the model uses (gate/up IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS; down
  IQ4_NL, Q2_0). The tool `expert_replica` checks it against `native_expert_grouped`: 192/192 bit for bit (48 layers x
  1-4 tokens, VRAM and PCIe launches); plain multiply + add, the negative control, differs everywhere.

The switch turns itself off (and says why in the log) without AVX-512, if a layer's format is not in the replica, or on a
GPU build without `-DSTRATA_SWIGLU_SEXP`. Without the switch nothing changes.

The replica reads IQ3_S grid entries with one AVX-512 gather per 64 weights instead of 16 scalar loads: the same table
values, so the same integer sums (`expert_replica` on all ten IQ3_S layers: 0 of 10,240 outputs differ from the GPU).
That kernel was bound by the scalar loads; with the gather the CPU expert time per decode window is 3.5% lower and
writing answers +0.3-0.4% (only 10 of the 48 layers are IQ3_S). `STRATA_REPLICA_GATHER=0` keeps the scalar loads.

Checked with kl.py (2,557 positions, slots pinned): with parity on, 7,200 slots against 7,150 / 7,000 / 6,500 slots
gives identical log-probabilities, 100% same top token, perplexity 4.447 at every placement (without parity the
placements disagree). With `--kv-resident 32768` against without it, also identical: perplexity 4.447 = 4.447. Together with part 3 the reply
no longer depends on the drafts, the timing, the expert placement or VRAM use.

**The cost:** the new exponential rounds differently from `__expf`, a one-time shift against today's output: perplexity
4.425 -> 4.469, 96.6% same top token, the same size as the placement drift above (perplexity 4.419-4.461).
Tool calls: 36/36 valid with and without it.

**The gain:** placement becomes a free speed setting, like the drafts in part 3. `--kv-resident 32768` keeps only the
last 32K tokens of KV in VRAM and frees it for ~1,600 more expert slots (8,798 against ~7,200 here). Official benchmark,
4 alternating rounds, medians:

| Engine | Chat, writes answers | Agent session, writes answers | 16K prompt, reads |
| --- | ---: | ---: | ---: |
| Parts 1-3 | 95.4 tokens/s | 98.1 tokens/s | 1,852 tokens/s |
| + parity | 94.6 tokens/s (-0.9%) | 98.5 tokens/s (+0.4%) | 1,857 tokens/s |
| + parity + `--kv-resident 32768` | 94.8 tokens/s (-0.6%) | **105.8 tokens/s (+7.8%)** | 1,850 tokens/s |

Parity alone costs nothing measurable. With `--kv-resident` every agent round (105.4-108.0) beat the best baseline round
(103.7); chat decode was flat in this run (+4% in an earlier sweep).

### 5. Larger prompt chunks with the same bits (`--prefill auto:32768` + `STRATA_PF_PIECE=8192`)

Reading a prompt in 32K-token chunks instead of 8K is faster, mostly because every expert that is not in VRAM is
copied and dequantized once per chunk. But it changes the output (perplexity 4.447 -> 4.469), for three reasons
found by hashing every row's hidden state after every half layer (`STRATA_PF_LAYER_DUMP`):

1. **Dense products depend on a row's place in the launch.** hipBLASLt / rocBLAS stagger their summation order by
   row tile, so a token at row 9,000 of a 32K launch gets other bits than at row 808 of an 8K one.
2. **Expert products depend on how many tokens the expert gets** (the exact gate/up kernel's order class, the down
   product's tile placement).
3. **The server reads a prompt in segments ending at its checkpoints**, so 8K chunks are counted from each
   segment's start, not from token 0.

`STRATA_PF_PIECE=P` keeps the large chunk but computes in P-token pieces at exactly the row offsets P-token chunks
have: dense products launch per piece; each expert is dequantized once and multiplies each piece's tokens with the
calls a P-token chunk makes (consecutive pieces of 65+ tokens share one gate/up launch: that kernel's order depends
only on the output column; the down product stays per piece, `tools/hip/pf_piece/down_order_check` shows hipBLASLt's
solution 2106 keeps a row's bits only where `(row / 96) % 4` is unchanged); the PLE block's sub-batches follow the
pieces. Conversation checkpoints that P-token chunks would have made inside a large chunk (every
`--prompt-cache-every` tokens) are taken there too, so a new prompt that shares a prefix with an earlier one resumes
from the same place.

Checked against `--prefill auto` (8K chunks), same build, slots pinned:

- kl.py: 2,557 positions identical, perplexity 4.447 = 4.447.
- Through the server with images and a control vector: 36 tool calls, 2 images, 18.8K / 35.9K / 51.1K-token
  documents and their follow-up turns, 44/44 replies byte-identical; the checkpoints at 16,384 / 32,768 / 49,152
  hash the same (`STRATA_CKPT_HASH=1`) and the prefix reuse is the same.

Speed (prompt reading, with parts 1-4):

| Prompt | 8K chunks | 32K + `STRATA_PF_PIECE=8192` | 32K plain (perplexity 4.469) |
| --- | ---: | ---: | ---: |
| fresh 32K prompt | 21.8 s | 18.8-19.3 s (**+13-16%**) | 16.9 s |
| 18.8K-token document (server) | 13.3 s | 12.0 s (**+11%**) | - |
| 48K continuation | 31.4 s | 28.2-29.1 s (**+8-11%**) | 26.1 s |

About half of the plain 32K gain stays: experts whose pieces get 2-64 tokens must keep the slower 3-split order the
8K reference uses, and the down product runs per piece. Writing answers is unchanged.

### 6. Drafts kept while the whole chain is likely to hold (`STRATA_SPEC_CUM=0.5`)

`--spec-min-p 0.5` keeps a draft in the verify window while that draft's own probability (from the draft layer) is at
least 0.5. A window costs more for every token it carries, though, and a draft only counts if every draft before it was
accepted too. `STRATA_SPEC_CUM=S` keeps drafts while the product of the probabilities so far (the chance that the whole
chain holds) is at least `S`, and the drafter stops at the same point. With part 3 the output does not depend on the
drafts, so this changes only the speed.

Measured on this card (verify windows logged with `STRATA_SPEC_LOG=<file>`):

- A window costs 11.2 ms plus 2.4 ms per verified token, a draft step 0.74 ms. The draft layer is well calibrated for
  its first draft and overconfident after it (second drafts at probability 0.8-0.9 held 57% of the time).
- Replayed over 604 full-depth windows: `--spec-min-p 0.5` 115.8 tokens/s (model), the cumulative rule at 0.5 118.0,
  at 0.4 with probabilities calibrated per draft depth 119.6, a perfect stop (knowing which drafts hold) 140.6. The
  draft layer's probabilities are what limits any such rule.
- Six 1,000-token prompts x 300 tokens, no lookup chain, the same tokens in every run, 3 alternating rounds (medians):
  104.09 -> 105.94 tokens/s (+1.8%). The calibrated variant (`STRATA_SPEC_CAL=1`, calibration learned while serving)
  was not better (+0.3% to +1.3%).
- `tools/strata_bench.py`, the settings above with `--lookup-chain 3`, 3 alternating rounds (medians):

| Test | `--spec-min-p 0.5` | + `STRATA_SPEC_CUM=0.5` | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 96.3 tokens/s | 102.5 tokens/s | **+6.4%** |
| Agent session, writes answers | 97.2 tokens/s | 99.2 tokens/s | **+2.1%** |
| Prompts, first tokens | | | unchanged |

Every round with the rule beat every round without it, in both tests.

A further opt-in, `STRATA_SPEC_LOOKUP_Q=0.95` + `STRATA_SPEC_DEPTH_DECAY=0.9` (with `STRATA_SPEC_CUM=0.3` and
`--spec-min-p 0.01`), counts a draft that the suffix lookup (prompt + output so far) also proposes as 0.95 and discounts
deeper drafts. A logistic fit over 1,167 logged windows ranked the lookup's agreement as the strongest sign that a draft
holds (the runner-up's probability and the entropy added nothing), and without the lookup chain it was +1.4% / +5.8%
on two prompt sets. With `--lookup-chain 3` and suffix drafts, which already use the lookup, the official benchmark
was a wash (short chat -2.5%, agent sessions +0.8%, 3 rounds), so it is not in the settings above.

### 7. Faster prompt experts and adaptive swaps from the PCIe fetches

Three changes with the same output (engine `89ef4423`), found by a read-only review of where the time goes and then
measured:

- **`STRATA_PF_DOWN_STREAMS=4`**: the prompt's expert down products (and their SwiGLU) of a 16-expert group run on 4
  streams forked from the compute stream and joined back before the group's buffers are reused, as part 2's gate/up
  products already do. A down product of ~100 tokens fills only ~27 of the card's workgroup slots. The calls are the
  same hipBLASLt solution with the same arguments, only those that need no workspace, each writing its own rows.
  Fresh prompts: 2K -3..-4%, 4K -2..-3%, 16K and 32K -2% read time (every round faster). 8 streams measured the same
  as 4. Do not raise `GPU_MAX_HW_QUEUES` to 8 on this card: every prompt got 10-20% slower.
- **`STRATA_PCIE_USAGE=1` + `STRATA_PCIE_KEEP=96`**: each layer sends about a third of its missed experts over PCIe
  (`--pcie-frac 0.35`) and drops the bytes after use, and between windows the adaptive tier copies ~35-50 experts from
  RAM into VRAM, which the next window waits for. Almost every one of those swaps missed one window earlier. Today's
  pick sends the last misses in routing order over PCIe, which covered 16% of the next round's swaps (replay of a
  served-settings routing dump); picking them by the tier's own usage count covers 63%. `STRATA_PCIE_KEEP=96` lands the
  fetched blobs in a 96-slot ring that keeps them for the window, and the tier copies such a swap inside VRAM. About 31
  of ~50 swaps per window now come from the ring, and the wait for the copies fell from 1.2-1.7 ms to 0.2-0.5 ms a
  window. Six 600-token prompts x 256 tokens, no lookup chain, the same tokens in every run, 5 alternating rounds
  (medians): 106.15 -> 110.48 tokens/s (**+4.1%**, every round faster). With part 4 the output does not depend on
  which experts the GPU or the CPU computes, so this changes only the speed.
- **IQ3_XXS rows on the CPU** (on by default, `STRATA_REPLICA_XXS=0` = before): part 4's CPU replica decodes IQ3_XXS
  (the gate/up type of 17 of the 48 layers in the IQ3_S pack) with one gather and a popcount sign mask instead of 16
  table loads and 8 sign lookups: the same table words, bit-identical to the GPU in `expert_replica` on all 17 layers;
  decode +0.7%.

Checked: teacher-forced KL against the previous engine 0.0000 (100% the same top token, perplexity 4.447 = 4.447),
the same generated tokens. `tools/strata_bench.py --long`, against engine `8928808b`, 3 alternating rounds (medians):

| Test | `8928808b` | `89ef4423` + the switches | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 100.1 tokens/s | 102.4 tokens/s | +2.3% |
| Short chat, first token | 0.84 s | 0.83 s | -1% |
| 4K prompt, reads | 1,419 tokens/s | 1,464 tokens/s | **+3.2%** |
| 16K prompt, reads | 1,920 tokens/s | 1,955 tokens/s | +1.8% |
| 32K prompt, reads | 1,993 tokens/s | 2,027 tokens/s | +1.7% |
| Agent session, first token per turn | 2.87 s | 2.78 s | **-3.1%** |
| Agent session, writes answers | 107.2 tokens/s | 109.1 tokens/s | +1.8% |

The prompt rows: every round faster but one 16K round (equal). The writing rows overlap (the lookup chain's drafts
follow timing, ~1-2% noise), so the fixed-draft measurement above is the better number for decode.

Also tried: upstream's `STRATA_DEQUANT_WIDE=1` (8 values a thread for the dense Q4_K/Q5_K weights) is bit-exact here
but 8-14% slower than the kernel it replaces, which already writes ~1.6 TB/s.

### 8. EXL3 experts: the routed experts in exllamav3's format (opt-in pack)

A different quantization of the same model's routed experts, so a different output: turboderp's
[EXL3](https://github.com/turboderp-org/exllamav3) quant of Qwen3.8-Flash-Next at 2.68 bits a weight
([`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3), revision
`2.68bpw_h6_ng8`). Its experts are trellis-coded (the `mul1` codebook: each weight is a 16-bit window of a bit stream,
multiplied out to a byte sum), 2.5 bits a weight in 40 layers and 3 bits in layers 0-3 and 44-47, with per-channel scales
and a 128-point Hadamard rotation on each side. `tools/exl3_pack.py` copies those tensors byte for byte into an
`experts.bin` and links everything else from the IQ3_S pack: attention, GDN, the shared expert, the router, the
n-gram table and the drafter still come from the IQ3_S GGUF. Only the routed experts differ, so the comparison below
is the experts alone.

| Routed experts (48 layers x 512) | IQ3_S pack (GSQ-RCO) | EXL3 2.68 pack |
| --- | ---: | ---: |
| Size | 50.3 GB | **39.5 GB** (-22%) |
| Bits a weight (scales included) | 3.33 | **2.61** |
| VRAM expert cache, same settings | ~8,800 slots | ~11,100 slots |

The rest of the model is shared: the IQ3_S GGUF (54.8 GB + 28.8 GB, which also hold the IQ3_S experts) stays on
disk, so the EXL3 pack adds 39.5 GB of disk, plus the 46.6 GB download while packing (without
`ngram_embedding.safetensors`, which Strata does not use). In RAM and VRAM the experts take 22% less.

**The same bits on the CPU and the GPU.** `include/strata/kernels/exl3_expert.hpp` is the arithmetic both compute:
`x' = H(x * suh)` in FP32 with fixed butterflies, int8 per 128 inputs (round half away from zero), exact int32 sums
`I = sum q * s` of the codebook byte sums, `acc = sum_j d_j I_j` left to right, `y' = A acc + B qs`, then `H`, `svh / 128`
and the `sexp` SwiGLU of part 4. So, like part 4, the output does not depend on which device computes an expert, and a
verify window gives every token the bits it gets alone. Checked: `tools/exl3_ref.py` (numpy) reproduces exllamav3's own
weight reconstruction exactly; `exl3_cpu_parity` and `exl3_gpu_parity` match it bit for bit (144 of 144 checks:
groups of 1-8 tokens, a PCIe pass's entry offsets, int8 and the Q15 option `STRATA_EXL3_ACT=15`); and kl.py with
11,150 or 2,000 experts in VRAM (42% or 5% of decode's expert lookups on the GPU, the rest on the CPU) gives
byte-identical log-probabilities at the same prompt chunk. (Compare at a fixed `--prefill` chunk: the automatic chunk
shrinks with the cache - 32K at 11,150 slots, 2,816 tokens at 2,000 - and a different chunk is a different
computation, for IQ3_S too. Part 5's `STRATA_PF_PIECE=8192` is exact only when the chunk is at least 8,192 tokens.)

**Kernels.**

- CPU: AVX-512 (VNNI, VBMI). A tile row's 16 states come from one `vpermi2b` of the byte-swapped tile, and `q * s` is
  one `vpdpbusd` of the product's four bytes against q repeated: 0.14 ms an expert for one token.
- GPU, decode (`STRATA_EXL3_V4=1`, default): one launch a layer. Input-transform blocks, then gate/up blocks (2 column
  groups x 10 k-waves), then down blocks (4 x 5), handing off through per-group counters (a block only ever waits for
  blocks dispatched before it). A lane decodes 32 consecutive trellis steps, which are two whole columns of a 16 x 16
  tile, so its integer sums need no shuffles; each block's `d_j I_j` meet in LDS and are summed in order. 85 us for
  a 32-expert, 40-entry layer window (the five-launch version: 117 us).
- GPU, prompts (`STRATA_PF_EXL3_FUSED=1`, default): up to 64 experts a launch on FP16 WMMA. The activations are rotated
  per expert (`x' = H(x * suh)`, FP16), each weight enters the tile as `1024 + s` (exact in FP16, the affine part
  corrected once per row), and the output rotation, SwiGLU and down's input rotation run between the two products.
  No dequantized weights and no per-expert GEMM calls: a 16K prompt's expert time fell from 6.2 s (dequantize + 2x
  hipBLASLt per expert, which IQ3_S still uses) to 2.0 s. This is the prompt path's arithmetic, not decode's (FP16
  activations): against the dequantize + GEMM path it differs by rounding (relative RMS 5e-4, `exl3_pf_check`);
  `STRATA_PF_EXL3_FUSED=0` brings that path back. With `STRATA_PF_PIECE=8192` and `--prefill auto:32768` it gives the
  8K-chunk run's log-probabilities byte for byte.

**Quality**, perplexity (see the README for what it means), paired against IQ3_S on the same positions:

| | Chat trace (45,588 positions) | Code and docs after long prompts (2,557 positions) |
| --- | ---: | ---: |
| BF16, the uncompressed model (turboderp's chart) | 1.3847 | - |
| Strata, IQ3_S experts | 1.4191 | 4.4465 |
| Strata, EXL3 2.68 experts | 1.4218 (+0.19%, CI -0.01..+0.39%) | **4.2122 (-5.3%, CI -2.8..-7.7%)** |
| exllamav3 2.68 (its own engine and weights) | 1.4166 (-0.18%) | 4.2176 |
| exllamav3 3.18 (its own engine and weights) | 1.4026 (-1.17%) | 4.2213 |

Against upstream v0.2.4.1's own IQ3_S (1.4187 and 4.4438; this fork's IQ3_S equals it within noise): EXL3 is +0.22%
on chat (95% CI +0.02 .. +0.42%: a real but very small difference) and -5.2% on code and docs (CI -2.6 .. -7.8%).
What the numbers mean: [docs/PERPLEXITY.md](PERPLEXITY.md).

The chat trace is turboderp's in-domain set; the second set is kl.py's texts (code and documentation read after 16K,
16K and 64K prompts, text tokens only). On chat the two packs are within 0.2%; on long code and docs EXL3 is clearly
better. The
0.37% that exllamav3's 2.68 keeps over Strata's on the chat trace is not the activations (Q15 activations changed
nothing) - most likely its non-expert weights (6-7 bits) against the GGUF's.

**Speed**, same engine and settings, `tools/strata_bench.py --long`, 3 alternating rounds, medians:

| Test | IQ3_S experts | EXL3 2.68 experts | Change |
| --- | ---: | ---: | ---: |
| Short chat, writes answers | 103.7 tokens/s | 115.8 tokens/s | **+11.7%** |
| Short chat, first token | 0.85 s | 0.40 s | **-53%** |
| 4K prompt, reads | 1,450 tokens/s | 1,880 tokens/s | **+29.7%** |
| 16K prompt, reads | 1,937 tokens/s | 2,251 tokens/s | **+16.2%** |
| 32K prompt, reads | 2,011 tokens/s | 2,279 tokens/s | **+13.3%** |
| Agent session, first token per turn | 2.80 s | 1.66 s | **-41%** |
| Agent session, writes answers | 104.1 tokens/s | 113.5 tokens/s | **+9.0%** |

Engine `7c5de68d` for both (the settings of parts 1-7), only `--pack` differs; every EXL3 round beat every IQ3_S
round in every row. Report: [bench-results/2026-10-25-...-exl3](bench-results/2026-10-25-community-rx-7900-xtx-gfx1100-exl3/).

Also checked before the LAN server moved to it: the real server code for 5 soak rounds (chats plain and streamed, a
6-turn conversation, 8K-32K prompts, an image, a tool call, parallel requests; no errors), and a hang that only the
engine showed (counters inside the scratch moved with the window size) fixed and covered by a check.

Notes from the kernel work (gfx1100, ROCm 10.2): write a decode step's instructions as asm groups of 8 states
(multiply x8, multiply-add x8, byte sum x8), because the compiler, scheduling for registers, otherwise chains every
step (159 -> 99 us); any scratch memory, even 152 bytes from a struct indexed at run time, slows wave launch badly
(99 -> 89 us); flat loads count in `lgkmcnt`, so an LDS wait also waits for them (use global address space); a
conditional prefetch becomes register copies that wait for the load; `v_dot4_i32_iu8` runs at half rate here.

### 9. The prompt's dequantization beside the products (`STRATA_PF_DQ_OVERLAP=1`, default on)

A GU_EXACT group's experts (part 2) are dequantized on their own stream into one of two buffer sets while the
compute stream runs the previous group's products from the other. The same kernels on the same inputs: kl.py
byte-identical with it on and off. With the LAN server's settings (8K chunks, no `STRATA_PF_DOWN_STREAMS`) fresh
IQ3_S prompts read 7-11% faster (4K 1,174 -> 1,302, 16K 1,599 -> 1,712 tokens/s). With this page's settings (part 5's
exact 32K chunks and part 7's down-product streams) it measured the same with and without (4K, 16K and 32K prompts,
2 rounds), so it matters only without those. `STRATA_PF_DQ_OVERLAP=0` turns it off.

### Tried on this card and not kept

- **Prefetching the next layer's experts.** Upstream's look-ahead (`RouterLookahead`: the next layer's router applied
  to this layer's MoE input) and Foresight swap space (`STRATA_FS_SLOTS`) run on HIP, with the same output. Here they
  were 3-4% slower: the prediction covers only 31-37% of the missed experts at about 4 copies per layer (precision
  0.35-0.48; this model's hyper-connections change the router input a lot from layer to layer), the predictor thread
  slows the CPU pool, and every 1.9 MB copy during a window adds about 14 us to the GPU's path (its reads of host
  memory slow down beside DMA). `STRATA_ROUTE_DUMP=<file>` writes the routing for offline scoring;
  `STRATA_FS_TAKE_FIRST=1` makes a landed slot take a CPU expert's place instead of a PCIe one's (better, still slower).
- **Cheaper kernel launches.** A dependent kernel in a HIP graph costs 2.8 us here, and raw AQL packets with the cache
  fence the kernel needs cost the same (HIP graphs already pre-build their packets). Without the queue's acquire fence a
  kernel costs 2.2 us and stays correct only if it invalidates its own caches first. HIP has no switch for that fence,
  and intercept queues (an HSA tools library) stall the decode window, so it is not used.
- **A cheaper draft layer.** `--mtp-q4 all`: drafts held less often, decode -7%. `--mtp-draft-vocab
  data/draft_vocab_en.bin`: drafting 16% faster with the same acceptance, decode within noise.
- **The adaptive tier's swap budget.** `--adapt-swaps` 160 / 80 / 40 decode the same within noise (fewer swaps wait
  less for their copies but leave more experts to the CPU); 0 (no adaptive tier) is 24% slower.
- **More expert slots.** `--vram-reserve-mib` 1024 / 768 / 512 gives 8,811 / 8,943 / 9,074 slots and +0.4% / +0.8%
  decode: the hit rate is already about 90%, so not worth less headroom for the desktop.
- **The hyper-connection down product on more blocks.** 4 or 2 rows a block instead of 8 (80 / 160 blocks, the same
  per-row arithmetic): -1.6% / -8%, because every block stages the activations again.

## Use it

Build the HIP engine for gfx1100 (the interleaved-copy path needs `-DSTRATA_HIP_MMVQ_IL`):

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
      "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-hip --target strata
```

For part 4 add `-DSTRATA_SWIGLU_SEXP` to `CMAKE_HIP_FLAGS` (a separate build directory keeps today's output available).

For **Qwen4-35B-A3B (`q4_lite`)**, build into a separate directory with `-DSTRATA_GEOMETRY=q4_lite`:

```bash
cmake -S engine -B build-q4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
      -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=OFF \
      "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata
```

All `q4_lite` RX 7900 XTX decode and prefill speedups are active by default (`STRATA_Q4_OPT=0` restores the unpatched path). For peak decode with universal multilingual drafting and full-VRAM KV (128K context fits with ~1.5 GiB free), pass `--max-context 131072 --kv int8 --spec 3 --spec-min-p 0.5 --mtp <mtp-rt> --mtp-draft-vocab terminal/data/draft_vocab.bin --mtp-q4 all` with `STRATA_SPEC_CUM=0.5`.

Then add to the `env` of your `strata-*.json` (all bit-exact):

```json
"STRATA_PF_GU_EXACT": "1",
"STRATA_WAIT_FUSE": "1", "STRATA_MMVQ_IL_PLAIN": "1", "STRATA_COMBINE_HITS": "1", "STRATA_ROUTE_PUB": "1",
"STRATA_WAIT_COMBINE": "1", "STRATA_PF_LEAN_ISSUE": "1", "STRATA_PF_COPY2": "1", "STRATA_IO_THREADS": "64",
"STRATA_IQ_MT_MIN": "1"
```

and, for deterministic decode with faster drafting, set its `args` to `--spec 6 --spec-min-p 0.5 --lookup-chain 3`.
With the part 4 build, also `"STRATA_CPU_PARITY": "1"` in `env` and `--kv-resident 32768` in `args`.
For part 5, `"STRATA_PF_PIECE": "8192"` in `env` and `--prefill auto:32768` in place of `--prefill auto` in `args`.
For part 6, `"STRATA_SPEC_CUM": "0.5"` in `env` (keep `--spec-min-p 0.5`).
For part 8, build an EXL3 pack (`tools/exl3_pack.py`, see the README) and point `--pack` at it, with the part 4 build
and `STRATA_CPU_PARITY=1`.

The log says whether it is on:

```
strata prefill: STRATA_PF_GU_EXACT: the experts' gate/up products from 2 tokens, 16 experts a launch (checked bit for bit against rocBLAS at 25 token counts); from 65 tokens on the Tensile kernel
strata generate: STRATA_CPU_PARITY: on (the CPU expert rows in the GPU's arithmetic, bit for bit)
```

`STRATA_PF_GU_EXACT=G` sets the group size (1 = 16, at most 64; it borrows about 10 MB of VRAM per expert while a
prompt is read). `STRATA_PF_GU_TENSILE=0` keeps the 65+ token experts on gu_exact's own kernel.

## Limits

Why this is a fork rather than an upstream pull request, and thanks to Strata: see the
[README](../README.md#why-a-fork-and-not-merged-upstream).

- Measured on one PC. The Tensile kernel is gfx1100 only; other cards keep gu_exact's own kernels, which follow
  rocBLAS's fallback order generally but were only checked here.
- The bit-exactness is against this ROCm's rocBLAS fallback. The start-up check is there for a different ROCm: if
  rocBLAS's order changes, the feature turns itself off.
- Not built for CUDA or SYCL. The new code is HIP-only and compiles to stubs elsewhere.
- Decode is unchanged by part 2; its gains are part 1's.
- Part 5 reproduces 8K chunks (`STRATA_PF_PIECE` must equal the chunk the reference reads with: 8192 = `--prefill
  auto` here). Single GPU only: a layer split or peer GPU takes no checkpoints inside a chunk.
- Part 8's fast GPU paths are built for this model's shapes (2560 x 640 experts) and 2.5- / 3-bit EXL3 layers; other
  shapes or bit widths fall back to slower kernels. Its CPU path needs AVX-512 (VNNI, VBMI).
- Part 4 needs AVX-512 (VNNI) on the CPU and was checked only for this model's formats. Its replica follows the GPU
  kernels' order as built here; a change to those kernels needs the `expert_replica` check again.
