# AI Agent Setup Guide — Carnelian (RX 7900 XTX)

Use this runbook when a user asks an AI coding agent (Claude Code, Codex, Antigravity, Cursor, OpenCode, etc.) to install, build, download models for, and launch **Carnelian** (`2026.12.3`, Strata `v0.2.32` / engine `0.1.82`) on a Linux machine with an **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)**.

> **Recommended default stack:** **Qwen4-35B-A3B `GSQ-RCO IQ3_S` + `Q8_0` n-gram + DFlash2 Q8** (`100%` of the `10,240` experts VRAM-resident in `12.22 GiB`, full **262K `int8` KV cache** in VRAM, **`5.3 GiB` free VRAM** post-load, **`301.9 tok/s`** direct median / **`351.4 tok/s`** N=6 peak / **`387.7 tok/s`** 64K needle decode, **`5.71K`** steady 4K / **`6.24K tok/s`** 16K cold prefill; **`6.74K`** with opt-in `STRATA_GDN_CHUNKED=1`).
>
> - For reasoning-heavy (`<think>`) workloads, **Dec 7 MTP (`blk.40`, `mtp-rt-native`)** hits **`311.7 tok/s`** `<think>` median (`334.8` peak, bit-exact) and **`6.21K tok/s`** 16K prefill (`5.1 GiB` free VRAM).
> - Keep Loop Transformer (`--loop on`) **off by default** unless the user explicitly asks for it.
> - All core `gfx1100` defaults (`STRATA_HIP_WAVE32_KERNELS=ON`, `STRATA_NH_IQD=1`, `STRATA_Q6_RDNA_WIDE=1`, `STRATA_IQ_NT=2`, `STRATA_DF2_NT=1`, `STRATA_SH_STREAM=1`, `STRATA_SIDE_MIXER=2`, `STRATA_ATTN_PRE75=1`, `STRATA_DF_PLE=1`, `STRATA_PF_LEAN_ISSUE=1`, `STRATA_ONE_TOKEN_COMMIT=1`) are **enabled automatically** on `q4_lite` Linux HIP `gfx1100` builds — no giant env block needed.

---

## 0. Preflight Checks

Before downloading large files (~39 GB total for `IQ3_S` + `Q8_0` n-gram + DFlash2) or compiling, check the target machine:

```bash
# 1. Confirm GPU is gfx1100 (RX 7900 XTX) and check free disk + RAM
lspci | grep -iE 'vga|3d|display'
rocminfo 2>/dev/null | grep -m2 -E 'Name:|gfx1100' || true
free -h
df -h

# 2. Check build & runtime tools
command -v git cmake ninja hipcc python3 curl
```

- **Disk space:** **Qwen4-35B-A3B `GSQ-RCO IQ3_S` + `Q8_0` n-gram** needs **~60 GB free** during setup (`16.61 GB` shard 1 + `21.76 GB` `Q8_0` n-gram table + `16.13 GB` split `trunk40` GGUF + `~1.8 GiB` `pack-gsq-iq3s` + `~1.3 GB` DFlash2 HF checkpoint & packed `.pack`). If `/` or `$HOME` is tight, ask the user for a data directory on another drive and export `DATA_DIR=/path/to/carnelian-data` (keep `CARNELIAN_DIR` on a fast SSD).
- **Host RAM:** **64 GB DDR5 recommended** (the `21.76 GB` `Q8_0` n-gram PLE table stays in host RAM/mmap; optional `40.96 GB` `BF16` n-gram requires 64+ GB RAM and ~80 GB disk).
- **ROCm toolchain:** Requires ROCm with `gfx1100` support (tested on ROCm 10.2 / TheRock nightly; system ROCm 6.x/7.x also works). If `hipcc` is inside a Python venv (TheRock pip install), export `PATH` to include its `bin` and `lib/llvm/bin`, and populate `"lib_dirs"` in the run config JSON (Step 5).
- **Network safety:** Bind `127.0.0.1` by default. Only bind `0.0.0.0` (LAN) when the user explicitly asks, and **always** require an API key (`STRATA_API_KEY` from `~/.config/strata/api_key`) on LAN.

---

## 1. Clone Carnelian & Set Up Python Environment

```bash
git clone https://github.com/android-imdad/Carnelian.git
cd Carnelian
CARNELIAN_DIR="$(pwd)"

# Create a lightweight Python venv for packing tools and the HTTP server (only numpy is required)
python3 -m venv .venv
.venv/bin/pip install --upgrade pip numpy
```

Choose where model files will live (default `$HOME/carnelian-models`, or another drive with >= 60 GB free):

```bash
export DATA_DIR="${DATA_DIR:-$HOME/carnelian-models}"
mkdir -p "$DATA_DIR/GSQ-RCO-IQ3_S/ngram" "$DATA_DIR/dflash2-hf"
```

---

## 2. Build the RX 7900 XTX Engine (`gfx1100`)

### Qwen4-35B-A3B (`q4_lite` geometry — compiles DFlash2 & `STRATA_WITH_LOOP` automatically)

```bash
cmake -S engine -B build-q4-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata -j"$(nproc)"

# Confirm version (0.1.82+)
./build-q4-hip/strata --version
```

*(Optional — only if the user also wants **Qwen3.8-Flash-Next 125B**, build without `-DSTRATA_GEOMETRY=q4_lite`; add `-DSTRATA_SWIGLU_SEXP` in `build-sexp` for CPU/GPU placement parity — see [Alternative Models](#alternative-models) below.)*

---

## 3. Download Required Model & Drafter Files

All files are public on Hugging Face (`curl -fLC -` resumes interrupted downloads automatically). Inform the user of total download sizes before starting.

### 3a. Qwen4-35B-A3B `GSQ-RCO IQ3_S` + `Q8_0` N-gram (~38.4 GB total)

```bash
BASE_HF="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main"
MODEL_DIR="$DATA_DIR/GSQ-RCO-IQ3_S"

# Shard 1 (16.61 GB: 40-layer trunk, routed IQ3_S/IQ2 experts, and blk.40 MTP layer)
curl -fL --retry 10 --retry-delay 5 --retry-connrefused -C - --progress-bar \
  "$BASE_HF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  -o "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"

# Shared PLE n-gram table at Q8_0 (21.76 GB; optional BF16 is ngram/Qwen4-35B-A3B-ngram-BF16.gguf, 40.96 GB)
curl -fL --retry 10 --retry-delay 5 --retry-connrefused -C - --progress-bar \
  "$BASE_HF/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" \
  -o "$MODEL_DIR/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"

# Symlink as shard 2 so tools expecting 00002-of-00002 find the shared n-gram table cleanly
ln -sfn "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" \
  "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
```

### 3b. DFlash2 Drafter — Recommended for Direct Decode (754 MB download)

```bash
DF2_HF="https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main"

curl -fLC - --progress-bar "$DF2_HF/config.json" \
  -o "$DATA_DIR/dflash2-hf/config.json"
curl -fLC - --progress-bar "$DF2_HF/model.safetensors" \
  -o "$DATA_DIR/dflash2-hf/model.safetensors"
```

### 3c. Optional: Loop Transformer Adapter (147 MB — only if user asks for `--loop on`)

```bash
curl -fLC - --progress-bar \
  "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Loop.safetensors" \
  -o "$DATA_DIR/Qwen4-35B-A3B-Loop.safetensors"

# Verify pinned SHA-256
echo "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2  $DATA_DIR/Qwen4-35B-A3B-Loop.safetensors" | sha256sum -c -
```

---

## 4. Prepare & Pack Runtime Files

Run all packing steps from `$CARNELIAN_DIR` using `.venv/bin/python`:

```bash
PY="$CARNELIAN_DIR/.venv/bin/python"
SHARD1="$DATA_DIR/GSQ-RCO-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"

# 1. Split the 40-layer trunk from shard 1 (16.13 GB byte-exact slice, no re-quantization)
"$PY" terminal/tools/qwen4_split_gguf.py \
  --gguf "$SHARD1" \
  --out "$DATA_DIR/qwen4-35b-a3b-gsq-rco-iq3s-trunk40.gguf"

# 2. Build dense pack (~1.8 GiB), native expert index, and tokenizer/chat_template
"$PY" terminal/tools/iq_pack.py \
  --gguf "$DATA_DIR/qwen4-35b-a3b-gsq-rco-iq3s-trunk40.gguf" \
  --compat-bf16 \
  --out "$DATA_DIR/pack-gsq-iq3s"

# 3. Generate neutral 40x256 expert profile (all 10,240 experts fit in 12.22 GiB VRAM)
"$PY" terminal/tools/qwen4_neutral_profile.py \
  "$DATA_DIR/expert-profile-40x256.bin"

# 4. Pack DFlash2 Q8_0 runtime file (539 MB, best speed & acceptance)
#    (Optional low-VRAM Q4 variant: add --q4_0 --q4_0-selector -> ~223 MB)
"$PY" terminal/tools/dflash2_pack.py \
  "$DATA_DIR/dflash2-hf/model.safetensors" \
  "$DATA_DIR/dflash2-hf/config.json" \
  "$DATA_DIR/dflash2-qwen4-q8.pack"
```

*(Optional — for **MTP**, best for `<think>` reasoning at `308.1 tok/s` bit-exact: extract the in-file `blk.40` MTP drafter directly from `SHARD1` in native precision, `~497 MiB`, zero extra download:)*

```bash
"$PY" terminal/tools/qwen4_mtp_rt.py \
  --gguf "$SHARD1" \
  --out "$DATA_DIR/mtp-rt-native" \
  --experts native
```

---

## 5. Write the Run Config JSON

Generate `$DATA_DIR/carnelian-qwen4-iq3s-df2.json` substituting the real absolute paths for `$CARNELIAN_DIR`, `$DATA_DIR`, and any custom ROCm `lib_dirs` (leave `"lib_dirs": []` if using system ROCm in `/opt/rocm/lib`):

> **CRITICAL for `server.py`:** Always include top-level `"drafting": "dflash2"`, `"dflash2": {...}`, and `"user_args": [...]` (or `"drafting": "manual"` to keep `"args"` untouched). Without those top-level keys, `strata_control.drafting` strips `--draft dflash2` or resets `--draft-conf` to `0.35` at server startup.

```json
{
 "exe": "/ABS/PATH/TO/Carnelian/build-q4-hip/strata",
 "args": [
  "--pack", "/ABS/PATH/TO/DATA_DIR/pack-gsq-iq3s",
  "--native", "/ABS/PATH/TO/DATA_DIR/qwen4-35b-a3b-gsq-rco-iq3s-trunk40.gguf",
  "--native-dense-gguf", "/ABS/PATH/TO/DATA_DIR/qwen4-35b-a3b-gsq-rco-iq3s-trunk40.gguf",
  "--ple-gguf", "/ABS/PATH/TO/DATA_DIR/GSQ-RCO-IQ3_S/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
  "--expert-profile", "/ABS/PATH/TO/DATA_DIR/expert-profile-40x256.bin",
  "--expert-cache", "auto",
  "--prefill", "auto",
  "--max-context", "262144",
  "--kv", "int8",
  "--vram-reserve-mib", "768",
  "--conversation-cache-mib", "4096",
  "--conversation-cache-slots", "4",
  "--conversation-cache-min-free-mib", "3072",
  "--draft", "dflash2",
  "--draft-model", "/ABS/PATH/TO/DATA_DIR/dflash2-qwen4-q8.pack",
  "--draft-tap", "block-input",
  "--draft-fallback", "none",
  "--spec", "6",
  "--draft-cap", "6",
  "--spec-min-p", "0",
  "--draft-conf", "0.4",
  "--lookup-chain", "3",
  "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin"
 ],
 "cwd": "/ABS/PATH/TO/Carnelian",
 "tokenizer": "/ABS/PATH/TO/DATA_DIR/pack-gsq-iq3s/tokenizer",
 "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s",
 "log": "/ABS/PATH/TO/DATA_DIR/carnelian-engine.log",
 "lib_dirs": [],
 "port": 8080,
 "backend": "hip",
 "env": {
  "HIP_VISIBLE_DEVICES": "0",
  "ROCR_VISIBLE_DEVICES": "0",
  "STRATA_HIPBLASLT_TUNING": "/ABS/PATH/TO/Carnelian/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"
 },
 "gpu": 0,
 "gpus_asked": true,
 "host": "127.0.0.1",
 "effort_position": "end",
 "drafting": "dflash2",
 "dflash2": {
  "pack": "/ABS/PATH/TO/DATA_DIR/dflash2-qwen4-q8.pack",
  "family": "qwen4",
  "tap": "block-input"
 },
 "user_args": [
  "--spec", "6",
  "--draft-conf", "0.4",
  "--lookup-chain", "3",
  "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin"
 ]
}
```

### Optional Config Variations
- **MTP instead of DFlash2 *(best `<think>` — `308.1 tok/s` median, bit-exact)*:** Set `"drafting": "mtp"`, omit `"dflash2"`, `"user_args"`, `--draft*`, and `--lookup-chain`; add `"--spec", "5", "--spec-min-p", "0.5", "--mtp", "/ABS/PATH/TO/DATA_DIR/mtp-rt-native", "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin"` to `"args"`. (Do **not** force `--mtp-q4 all` on `IQ3_S` — `mtp-rt-native` already leaves `5.0 GiB` VRAM free and scores higher acceptance/speed.)
- **Opt-in faster prefill (`STRATA_GDN_CHUNKED=1`):** Add `"STRATA_GDN_CHUNKED": "1"` to `"env"` to lift cold prefill from `5.37K–5.51K / 6.20K–6.25K` to **`5.76K–5.84K / 6.67K–6.68K tok/s`** (**98.1%** of practical ceiling; bit-exact decode, kept opt-in to hold short/4K KLD low).
- **Opt-in Loop Transformer (`--loop on`, off by default):** Add `"--loop-adapter", "/ABS/PATH/TO/DATA_DIR/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal"` to `"args"` and top-level `"loop_direct_t1": true` so direct requests bypass to `T=1`. *(Note: Loop was verified on `UD-IQ4_XS` with `--vram-reserve-mib 512`; verify acceptance/quality if enabling on `GSQ-RCO IQ3_S`.)*

---

## 6. Start the Server

### Localhost (default)

```bash
cd "$CARNELIAN_DIR/terminal"
"$CARNELIAN_DIR/.venv/bin/python" serve/server.py \
  --engine strata \
  --config "$DATA_DIR/carnelian-qwen4-iq3s-df2.json" \
  --host 127.0.0.1 --port 8080
```

### LAN Access (only when the user requests it — always with an API key)

```bash
KEYFILE="$HOME/.config/strata/api_key"
if [ ! -s "$KEYFILE" ]; then
  mkdir -p "$(dirname "$KEYFILE")"
  (umask 077 && "$CARNELIAN_DIR/.venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$KEYFILE")
fi
export STRATA_API_KEY="$(tr -d '\r\n' < "$KEYFILE")"

cd "$CARNELIAN_DIR/terminal"
"$CARNELIAN_DIR/.venv/bin/python" serve/server.py \
  --engine strata \
  --config "$DATA_DIR/carnelian-qwen4-iq3s-df2.json" \
  --host 0.0.0.0 --port 8080
```

*(Never print `STRATA_API_KEY` into logs; tell the user they can read it locally via `cat ~/.config/strata/api_key`.)*

---

## 7. Verify the Live Service

```bash
# 1. Health check (confirm loaded=true, family="qwen4", max_context=262144)
curl -fsS http://127.0.0.1:8080/health

# 2. Live completion smoke test (add -H "Authorization: Bearer $STRATA_API_KEY" on LAN)
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3_s","messages":[{"role":"user","content":"What is 17 * 23? Reply in one sentence."}],"max_tokens":128,"reasoning_effort":"low"}'

# 3. Verify 100% resident experts, engine version, & DFlash2 active in the engine log
grep -E "session is up|expert cache 10240|strata dflash2:|were free|drafts accepted" "$DATA_DIR/carnelian-engine.log"
```

Expected log confirmation (`GSQ-RCO IQ3_S` + DFlash2 Q8):
- `strata generate: session is up (engine 0.1.77)`
- `strata generate: expert cache 10240 slots, 12.22 GiB of VRAM`
- `strata dflash2: 40525-token draft head (64.9 MiB), drafter 604 MiB of VRAM (Q8_0 weights)`
- `~5,364 MiB` (`~5.2 GiB`) VRAM free after full load (with full 262K `int8` KV allocated)
- `drafts accepted` > 0 and decode throughput ~`231–347 tok/s` (`301.7` direct / `299.7` `<think>` median; `357.1 tok/s` at 64K needle recall).

---

## Alternative Models

### Qwen4-35B-A3B `UD-IQ4_XS` (Unsloth, ~30.5 GB total)
If the user explicitly wants `UD-IQ4_XS` instead of `GSQ-RCO IQ3_S` (uses `16.25 GiB` VRAM for experts — `4.03 GiB` heavier, so cap `--max-context 131072` to keep `~1.7 GiB` free VRAM):
- Download `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (~20 GB) and `00002-of-00002.gguf` (~10.5 GB) from `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS`.
- Run the exact same Step 4 split/pack pipeline (`pack-ud-iq4xs`, `trunk40.gguf`, `dflash2-qwen4-q8.pack`). If combining **Loop (`--loop on`) + DFlash2**, drop `--vram-reserve-mib` from `768` to `512`.

### Qwen3.8-Flash-Next 125B `GSQ-RCO IQ3_S` (partial VRAM residency, `144.3 tok/s` DFlash2)
- **Build:** Omit `-DSTRATA_GEOMETRY=q4_lite` (add `-DSTRATA_SWIGLU_SEXP` to `CMAKE_HIP_FLAGS` for `build-sexp` CPU/GPU parity on AVX-512 CPUs).
- **Model:** `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (`IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`).
- **DFlash2 drafter (`~324 MiB` packed):** Download `incoai/Qwen3.8-Flash-Next-DFlash2` (`config.json` + `model.safetensors`, `~1.2 GB`) and pack with `dflash2_pack.py --q4_0 --q4_0-selector`.
- **Key args:** `--kv int8 --kv-resident 32768 --vram-reserve-mib 768 --draft dflash2 --draft-model <pack> --draft-tap output --draft-fallback none --spec 6 --draft-cap 6 --spec-min-p 0 --draft-conf 0.50 --lookup-chain 3 --mtp-draft-vocab .../draft_vocab_en_agent.bin` (`9,194 / 24,576` experts resident, `93.1%` hit). See [README.md](../README.md#recommended-settings) for the full env block and [docs/RX7900XTX.md](RX7900XTX.md) for EXL3 2.68 bpw packs (or [docs/AI_SETUP.md](AI_SETUP.md) for upstream's prebuilt Terminal flow).

---

## Agent Guardrails (RX 7900 XTX / ROCm)

- **Do not** set `STRATA_FUSE_HEAD_GR=1` (breaks output quality on `gfx1100`, PPL ~15).
- **Do not** set `STRATA_COPY_HIP_PRIO=1` (can hang the engine on `gfx1100`).
- **Do not** enable `STRATA_SH_STREAM=1` or `STRATA_SIDE_MIXER=1|2` on **partial-residency Flash-Next 125B** (deadlocks doorbell spin graphs `#267`; both are safe and auto-enabled only on 100%-resident `q4_lite`).
- **Do not** use `--kv q4_0` on Qwen4-35B `GSQ-RCO IQ3_S` (`-12.9%` decode regression; full 262K `int8` KV already fits with `5.2 GiB` VRAM free).
- **Do not** omit `"drafting": "dflash2"` / `"dflash2": {...}` / `"user_args": [...]` (or `"drafting": "manual"`) when launching DFlash2 via `server.py`, or flags will be stripped/overwritten.
- **Do** disable matrix-core/fast defaults with `STRATA_GFX11_WMMA_DEFAULTS=0` (or all RDNA3 switches with `STRATA_GFX11_DEFAULTS=0`) if debugging numeric drift. See [README.md](../README.md#quick-start) and [docs/RX7900XTX.md](RX7900XTX.md).
