// include/strata/core/lora_loader.hpp - CPU loader, format normalizer, and rank-axis stacker for PEFT (.safetensors)
// and llama.cpp (.gguf) LoRA adapters.
//
// Pure C++20 (no CUDA/HIP headers) so it compiles identically on CPU test builds, CUDA, HIP, Metal, and SYCL.
//
// Supported formats:
//   * Hugging Face PEFT directory (`adapter_config.json` + `adapter_model.safetensors`) or direct `.safetensors` file
//     (auto-reads sibling `adapter_config.json` if present)
//   * llama.cpp `.gguf` LoRA adapter (`F32`, `F16`, `BF16`), including fused `attn_qkv_gate` / `ssm_beta_alpha`
//     and 3D routed-expert `ffn_down_exps`
//
// Supported targets:
//   * All 13 dense per-layer projections (GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router gate, shared expert gate/up/down)
//   * Per-layer 3D routed-expert `down_proj` (`mlp.experts.lora_{A,B}` in PEFT, `blk.*.ffn_down_exps` in GGUF)
//   * Global `lm_head` (`output.weight`)
//
// Multiple adapters are stacked mathematically along the rank axis:
//   y = W x + sum_i scale_i * B_i (A_i x) = W x + [scale_1 B_1, scale_2 B_2, ...] ([A_1; A_2; ...] x)
// so any number of stacked PEFT and/or GGUF adapters execute in a single kernel launch pair per target.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

enum class LoraTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

const char* lora_target_name(LoraTarget t);

/// Parsed CLI adapter specification: `<path>` or `<path>:<scale>`.
struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

/// Parse `<path>` or `<path>:<scale>`. If the full string exists on disk as-is, treat it as a path with scale 1.0.
bool parse_lora_spec(const std::string& raw, LoraSpec& out, std::string& err);

/// Minimal model geometry descriptor required for shape validation, fused GDN splitting, and V-head ordering.
struct LoraModelGeom {
    int64_t n_layers = 40;
    int64_t n_embd = 2048;
    int64_t n_vocab = 248320;
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t qsa_interval = 4;
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 32;
    int64_t ssm_conv_channels = 8192;
    int64_t ssm_value_dim = 4096;
    int64_t n_expert = 256;
    int64_t n_ff = 512;
    int64_t n_ff_shexp = 512;
    /// True if engine GDN kernels use HF grouped V-head pairing (`head / (h_v / h_k)`, STRATA_GDN_PAIR_GROUPED);
    /// false if engine GDN kernels use GGUF tiled V-head pairing (`head % h_k`, default strata GGUF engine).
    bool gdn_pair_grouped =
#if defined(STRATA_GDN_PAIR_GROUPED)
        true;
#else
        false;
#endif
};

/// Stacked host FP32 dense LoRA matrices for a single `(layer, target)` or `lm_head`.
struct LoraDenseHost {
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    std::vector<float> a;      ///< [rank, in_dim] row-major
    std::vector<float> b_eff;  ///< [out_dim, rank] row-major (effective scale pre-folded)
    bool valid() const { return rank > 0 && !a.empty() && !b_eff.empty(); }
};

/// Stacked host FP32 3D routed-expert `down_proj` LoRA for a single layer.
struct LoraMoeDownHost {
    int n_expert = 0;
    int n_ff = 0;
    int n_embd = 0;
    int rank = 0;
    std::vector<float> a;      ///< [n_expert, rank, n_ff] row-major
    std::vector<float> b_eff;  ///< [n_expert, n_embd, rank] row-major (effective scale pre-folded)
    bool valid() const { return rank > 0 && !a.empty() && !b_eff.empty(); }
};

/// Per-adapter summary info for diagnostics & startup logs.
struct LoraAdapterInfo {
    std::string path;
    std::string format;  ///< "peft" or "gguf"
    float user_scale = 1.0f;
    float default_alpha = 0.0f;
    int max_rank = 0;
    int dense_hooks = 0;
    int moe_down_layers = 0;
    bool has_lm_head = false;
    int zero_pruned = 0;
    int skipped_tensors = 0;
    std::vector<std::string> skipped_examples;
};

/// Complete stacked host LoRA bundle ready for GPU upload (or CPU parity testing).
struct LoraHostBundle {
    LoraModelGeom geom;
    float global_scale = 1.0f;
    std::vector<LoraAdapterInfo> adapters;
    /// Dense per-layer pairs: `[layer * kCount + target]`.
    std::vector<LoraDenseHost> dense;
    /// Per-layer 3D routed-expert `down_proj`: `[layer]`.
    std::vector<LoraMoeDownHost> moe_down;
    /// Global `lm_head` (`output.weight`).
    LoraDenseHost lm_head;

    int total_dense_hooks = 0;
    int total_moe_down_layers = 0;
    int max_dense_rank = 0;
    int max_moe_down_rank = 0;
    int max_in_dim = 0;
    uint64_t fingerprint = 0;  ///< Deterministic non-zero hash when active (0 when empty/all-zero)

    bool empty() const {
        return total_dense_hooks == 0 && total_moe_down_layers == 0 && !lm_head.valid();
    }

    const LoraDenseHost& dense_at(int64_t layer, LoraTarget t) const {
        return dense[(size_t) layer * (size_t) LoraTarget::kCount + (size_t) t];
    }
    LoraDenseHost& dense_at(int64_t layer, LoraTarget t) {
        return dense[(size_t) layer * (size_t) LoraTarget::kCount + (size_t) t];
    }
};

/// Load and rank-stack one or more PEFT / GGUF LoRAs against `geom`.
/// Every adapter's effective scale is `spec.scale * global_scale * adapter_alpha_over_r`.
/// Returns true on success (even if all scales are 0, in which case `out.empty() == true`).
bool lora_load_stack(const std::vector<LoraSpec>& specs, float global_scale, const LoraModelGeom& geom,
                     LoraHostBundle& out, std::string& summary, std::string& err);

}  // namespace strata::core
