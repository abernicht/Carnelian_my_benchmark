// include/strata/kernels/lora_adapter.hpp - Opt-in stackable PEFT / GGUF LoRA runtime for Strata / Carnelian.
//
// Zero overhead and bit-identical when unloaded (`lora_adapter().loaded() == false`).
// Supports arbitrary stacking of multiple PEFT (.safetensors) and llama.cpp (.gguf) LoRAs along the rank axis:
//   * All 13 dense per-layer projections (GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router gate, shared expert gate/up/down)
//   * Per-layer 3D routed-expert `down_proj` (`mlp.experts` / `ffn_down_exps`, stored FP16 on GPU, accumulated FP32)
//   * Global `lm_head` (`output.weight`)
//
// CUDA/HIP-graph-safe: decode windows (n_tok <= 64, out_dim <= 16384) execute on high-CU vectorized kernels with
// dedicated per-stream scratch slots (100% concurrent-stream-safe across cs / side_ / side2_ / sh_cs_); prefill
// batches and lm_head use custom Wave32/Warp32 vectorized kernels over a compact fixed scratch buffer (zero cuBLAS/hipBLAS).
#pragma once

#include "strata/core/lora_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

using LoraTarget = strata::core::LoraTarget;
using LoraSpec = strata::core::LoraSpec;
using LoraModelGeom = strata::core::LoraModelGeom;

struct LoraDenseDev {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [rank, out_dim] FP32 row-major (transposed, scale pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct LoraMoeDownDev {
    const uint16_t* a_f16 = nullptr;      ///< device [n_expert, rank, n_ff] FP16 row-major
    const uint16_t* b_eff_f16 = nullptr;  ///< device [n_expert, rank, n_embd] FP16 row-major (transposed, scale pre-folded)
    int n_expert = 0;
    int n_ff = 0;
    int n_embd = 0;
    int rank = 0;
    bool valid() const { return a_f16 != nullptr && b_eff_f16 != nullptr && rank > 0; }
};

/// Input layout of routed-expert SwiGLU intermediate H in prefill MoE paths.
enum class LoraMoeHFmt : int {
    kF32 = 0,     ///< [rows, n_ff] float32 (MMQ path)
    kF16 = 1,     ///< [rows, n_ff] uint16_t IEEE FP16 (WMMA / FP16 / fused h11p/h12p/p1a)
    kActI8 = 2,   ///< fused ActI8: 80 bytes per 64 values (64 int8 codes + float d0 + float d1 + 8 pad)
};

/// Fixed-size expert-ID map passed by value into prefill 3D MoE LoRA kernels (zero H2D memcpy / stream races).
struct LoraExpIdBatch {
    static constexpr int kMax = 256;
    int32_t ids[kMax] = {};
    int count = 0;
};

struct LoraAdapter {
    bool is_loaded = false;
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int total_dense_hooks = 0;
    int total_moe_down_layers = 0;
    int max_dense_rank = 0;
    int max_moe_down_rank = 0;
    bool has_lm_head_flag = false;
    bool has_any_mixer_in_flag = false;  ///< true if any layer has GDN qkv/z/a/b or QSA q/k/v LoRA
    uint64_t fingerprint = 0;            ///< deterministic non-zero hash when active (for session cache isolation)
    size_t vram_bytes = 0;
    std::vector<strata::core::LoraAdapterInfo> adapters;

    // Fast host bitmasks per layer (populated at load time so hot loops need zero device store lookups):
    std::vector<uint32_t> layer_dense_mask;  ///< bit (1u << (int)target) per layer
    std::vector<uint8_t> layer_moe_down;     ///< 1 if layer has 3D routed-expert down_proj LoRA

    bool loaded() const { return is_loaded; }

    bool has_target(int64_t layer, LoraTarget t) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        return (layer_dense_mask[(size_t) layer] & (1u << (int) t)) != 0u;
    }

    bool has_gdn_in(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kGdnQkv) | (1u << (int) LoraTarget::kGdnZ) |
                               (1u << (int) LoraTarget::kGdnA) | (1u << (int) LoraTarget::kGdnB);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_gdn_ab(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kGdnA) | (1u << (int) LoraTarget::kGdnB);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_gdn_any(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kGdnQkv) | (1u << (int) LoraTarget::kGdnZ) |
                               (1u << (int) LoraTarget::kGdnA) | (1u << (int) LoraTarget::kGdnB) |
                               (1u << (int) LoraTarget::kGdnOut);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_qsa_in(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kQsaQ) | (1u << (int) LoraTarget::kQsaK) |
                               (1u << (int) LoraTarget::kQsaV);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_qsa_any(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kQsaQ) | (1u << (int) LoraTarget::kQsaK) |
                               (1u << (int) LoraTarget::kQsaV) | (1u << (int) LoraTarget::kQsaO);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_sh_any(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_dense_mask.size()) return false;
        constexpr uint32_t m = (1u << (int) LoraTarget::kShGate) | (1u << (int) LoraTarget::kShUp) |
                               (1u << (int) LoraTarget::kShDown);
        return (layer_dense_mask[(size_t) layer] & m) != 0u;
    }

    bool has_moe_down(int64_t layer) const {
        if (!is_loaded || layer < 0 || (size_t) layer >= layer_moe_down.size()) return false;
        return layer_moe_down[(size_t) layer] != 0;
    }

    bool has_lm_head() const { return is_loaded && has_lm_head_flag; }

    /// Device-table lookup on the current CUDA/HIP device.
    const LoraDenseDev* dense(int64_t layer, LoraTarget target) const;
    const LoraDenseDev* lm_head() const;
    const LoraMoeDownDev* moe_down(int64_t layer) const;
};

/// Global loaded LoRA adapter stack (unloaded by default).
const LoraAdapter& lora_adapter();

/// Load and rank-stack one or more PEFT / GGUF LoRAs onto the current CUDA/HIP device.
bool lora_adapter_load(const std::vector<LoraSpec>& specs, float global_scale, const LoraModelGeom& geom,
                       std::string& summary, std::string& err);

/// Replicate the loaded LoRA adapter stack onto the current CUDA/HIP device (for `--layer-split` multi-GPU).
bool lora_adapter_replicate(std::string& err);

/// Free all device & host memory held by the global LoRA adapter stack.
void lora_adapter_free();

/// Dense LoRA add: `y += (x @ A^T) @ B_eff^T` for `n_tok` FP32 rows. No-op if target is absent on `layer`.
void lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok, void* stream);

/// Dense LoRA add reading IEEE FP16 (`uint16_t`) activations `x_f16` (prefill path).
void lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok,
                  void* stream);

/// Dense LoRA add reading BF16 (`uint16_t`) activations `x_bf16` (prefill path).
void lora_add_bf16(const uint16_t* x_bf16, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok,
                   void* stream);

/// Paired dense LoRA add sharing FP32 input `x` (e.g. shared-expert gate+up, QSA k+v). Single fused launch in decode.
void lora_add_pair(const float* x, int x_ld, float* y0, int y0_ld, LoraTarget t0, float* y1, int y1_ld, LoraTarget t1,
                   int64_t layer, int n_tok, void* stream);

/// Global `lm_head` LoRA add: `logits += (x @ A^T) @ B_eff^T`.
void lora_add_lm_head(const float* x, int x_ld, float* logits, int logits_ld, int n_tok, void* stream);

/// Batched GDN alpha/beta epilogue for `n_tok` rows (available regardless of STRATA_WITH_LOOP):
///   gate_out[t, h] = softplus(alpha[t, h] + dt[h]) * ssm_a[h]
///   beta_out[t, h] = sigmoid(beta[t, h])
void lora_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// Fused GDN alpha/beta LoRA add + softplus/sigmoid epilogue in a single zero-scratch launch (stream-safe on `side_`).
void lora_gdn_ab_add_epilogue(const float* x, int x_ld, const float* alpha, const float* beta, const float* dt,
                              const float* ssm_a, float* gate_out, float* beta_out, int64_t layer, int hv, int n_tok,
                              void* stream);

/// Decode 3D routed-expert `down_proj` LoRA add reading Q8_1 `hq` from `native_expert_grouped`'s scratch.
/// Processes grouped entries `i in [grp_start[0], grp_start[n_groups[0]])` (bounded by `cap_entries`),
/// mapping each entry to `dst = ent_dst[i]`, expert `e = ids[dst]`, and accumulating into `out[dst * n_embd]`.
void lora_moe_down_add_q8_1(int64_t layer, const void* hq_q8_1, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_dst, const int32_t* ids, int cap_entries, float* out, void* stream);

/// Prefill 3D routed-expert `down_proj` LoRA add for a single expert `expert_id` on `n_rows` contiguous rows.
void lora_moe_down_add_single(int64_t layer, int32_t expert_id, const void* h, LoraMoeHFmt fmt, int n_rows, float* dm,
                              void* stream);

/// Prefill 3D routed-expert `down_proj` LoRA add over `n_groups` contiguous experts bounded by device
/// `bounds[0 .. n_groups]` (relative to `h_row_base` / `dm_row_base`).
/// If `batch_ids.count > 0`, group `g` uses expert `batch_ids.ids[g]`; otherwise expert `expert_offset + g`.
/// When `dm_is_f16` is true, `dm` is treated as IEEE FP16 (`uint16_t*`) with saturated FP16 RMW.
void lora_moe_down_add_grouped(int64_t layer, const void* h, LoraMoeHFmt fmt, const int32_t* bounds, int n_groups,
                               int total_rows, int expert_offset, const LoraExpIdBatch& batch_ids, float* dm,
                               void* stream, bool dm_is_f16 = false);

/// Host CPU fallback for 3D routed-expert `down_proj` LoRA (used by partial-residency CPU expert pool).
/// Adds `(B_eff[e] @ (A[e] @ h))` into `out[0..n_embd-1]` in FP32. No-op if `layer` has no routed-expert LoRA.
void lora_moe_down_add_host(int64_t layer, int32_t expert_id, const float* h, float* out);

}  // namespace strata::kernels
