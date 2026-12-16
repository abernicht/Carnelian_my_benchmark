// tests/core/lora_loader_test.cpp - Host unit tests for PEFT (.safetensors) & llama.cpp (.gguf) LoRA loading,
// fused GDN splitting, V-head permutation, 3D routed-expert layout, rank-axis stacking, and error rejection.
#include "strata/core/lora_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::core;

static int g_fail = 0;

static void check(bool ok, const char* what) {
    std::printf("  %-86s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// ---------------- Minimal Safetensors & GGUF v3 Writers for Synthetic Tests ----------------

struct StTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

static bool write_safetensors(const fs::path& path, const std::vector<StTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr += ",";
        const uint64_t nb = (uint64_t) t.data.size() * sizeof(float);
        hdr += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(t.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
        off += nb;
    }
    hdr += "}";
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hlen);
    for (const auto& t : tensors) {
        if (!t.data.empty())
            f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) (t.data.size() * sizeof(float)));
    }
    return (bool) f;
}

static bool write_text(const fs::path& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(content.data(), (std::streamsize) content.size());
    return (bool) f;
}

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> ne;  // GGML order: ne[0] = fastest-varying (innermost / cols)
    std::vector<float> data;
};

static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t p = b.size();
    b.resize(p + 4);
    std::memcpy(b.data() + p, &v, 4);
}
static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t p = b.size();
    b.resize(p + 8);
    std::memcpy(b.data() + p, &v, 8);
}
static void append_f32(std::vector<uint8_t>& b, float v) {
    const size_t p = b.size();
    b.resize(p + 4);
    std::memcpy(b.data() + p, &v, 4);
}
static void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, (uint64_t) s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static bool write_gguf_v3(const fs::path& path, float lora_alpha, const std::vector<GgufTensor>& tensors) {
    std::vector<uint8_t> hdr;
    // Magic "GGUF", version 3
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    append_u32(hdr, 3);
    append_u64(hdr, (uint64_t) tensors.size());
    append_u64(hdr, 2);  // 2 metadata KVs: general.type, adapter.lora.alpha
    // KV 0: general.type = "adapter" (GGUF_TYPE_STRING = 8)
    append_str(hdr, "general.type");
    append_u32(hdr, 8);
    append_str(hdr, "adapter");
    // KV 1: adapter.lora.alpha = float (GGUF_TYPE_FLOAT32 = 6)
    append_str(hdr, "adapter.lora.alpha");
    append_u32(hdr, 6);
    append_f32(hdr, lora_alpha);

    const uint64_t align = 32;
    uint64_t data_off = 0;
    std::vector<uint64_t> offs;
    for (const auto& t : tensors) {
        offs.push_back(data_off);
        append_str(hdr, t.name);
        append_u32(hdr, (uint32_t) t.ne.size());
        for (uint64_t d : t.ne) append_u64(hdr, d);
        append_u32(hdr, 0);  // GGML_TYPE_F32
        append_u64(hdr, data_off);
        const uint64_t nb = (uint64_t) t.data.size() * sizeof(float);
        data_off += (nb + align - 1) & ~(align - 1);
    }
    const size_t data_start = (hdr.size() + align - 1) & ~(align - 1);
    hdr.resize(data_start, 0);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const size_t nb = t.data.size() * sizeof(float);
        f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) nb);
        const size_t pad = ((nb + align - 1) & ~(align - 1)) - nb;
        if (pad > 0) {
            std::vector<uint8_t> z(pad, 0);
            f.write(reinterpret_cast<const char*>(z.data()), (std::streamsize) pad);
        }
    }
    return (bool) f;
}

// ---------------- Math Helpers ----------------

static float det_val(int seed, int idx) {
    // Deterministic non-trivial value in [-0.5, 0.5]
    uint32_t x = (uint32_t) (seed * 2654435761u + idx * 2246822519u);
    x ^= x >> 13;
    x *= 1274126177u;
    x ^= x >> 16;
    return ((float) (x & 0xffffu) / 65535.0f) - 0.5f;
}

static std::vector<float> make_mat(int rows, int cols, int seed) {
    std::vector<float> v((size_t) rows * (size_t) cols);
    for (int i = 0; i < rows * cols; ++i) v[(size_t) i] = det_val(seed, i);
    return v;
}

// Compute delta = B_eff [out, r] @ A [r, in] -> [out, in]
static std::vector<float> dense_delta(const LoraDenseHost& d) {
    std::vector<float> out((size_t) d.out_dim * (size_t) d.in_dim, 0.0f);
    for (int o = 0; o < d.out_dim; ++o) {
        for (int i = 0; i < d.in_dim; ++i) {
            double acc = 0.0;
            for (int r = 0; r < d.rank; ++r) {
                acc += (double) d.b_eff[(size_t) o * (size_t) d.rank + (size_t) r] *
                       (double) d.a[(size_t) r * (size_t) d.in_dim + (size_t) i];
            }
            out[(size_t) o * (size_t) d.in_dim + (size_t) i] = (float) acc;
        }
    }
    return out;
}

// Compute expert e delta = B_eff[e] [out, r] @ A[e] [r, in] -> [out, in]
static std::vector<float> moe_expert_delta(const LoraMoeDownHost& m, int e) {
    std::vector<float> out((size_t) m.n_embd * (size_t) m.n_ff, 0.0f);
    const float* ae = m.a.data() + (size_t) e * (size_t) m.rank * (size_t) m.n_ff;
    const float* be = m.b_eff.data() + (size_t) e * (size_t) m.n_embd * (size_t) m.rank;
    for (int o = 0; o < m.n_embd; ++o) {
        for (int i = 0; i < m.n_ff; ++i) {
            double acc = 0.0;
            for (int r = 0; r < m.rank; ++r) {
                acc += (double) be[(size_t) o * (size_t) m.rank + (size_t) r] *
                       (double) ae[(size_t) r * (size_t) m.n_ff + (size_t) i];
            }
            out[(size_t) o * (size_t) m.n_ff + (size_t) i] = (float) acc;
        }
    }
    return out;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

// Permute HF grouped [hk, vpk] -> GGUF tiled [vpk, hk] on rows of [rows, cols] starting at row_off
static void perm_rows_hf_to_gguf(std::vector<float>& mat, int cols, int row_off, int hk, int vpk, int dv) {
    const int n_heads = hk * vpk;
    const int n_rows = n_heads * dv;
    std::vector<float> tmp((size_t) n_rows * (size_t) cols);
    for (int kh = 0; kh < hk; ++kh) {
        for (int vi = 0; vi < vpk; ++vi) {
            const int src_h = kh * vpk + vi;
            const int dst_h = vi * hk + kh;
            std::memcpy(tmp.data() + (size_t) dst_h * (size_t) dv * (size_t) cols,
                        mat.data() + (size_t) (row_off + src_h * dv) * (size_t) cols,
                        (size_t) dv * (size_t) cols * sizeof(float));
        }
    }
    std::memcpy(mat.data() + (size_t) row_off * (size_t) cols, tmp.data(), tmp.size() * sizeof(float));
}

// Permute HF grouped [hk, vpk] -> GGUF tiled [vpk, hk] on cols of [rows, cols]
static void perm_cols_hf_to_gguf(std::vector<float>& mat, int rows, int cols, int hk, int vpk, int dv) {
    std::vector<float> tmp((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (int kh = 0; kh < hk; ++kh) {
            for (int vi = 0; vi < vpk; ++vi) {
                const int src_h = kh * vpk + vi;
                const int dst_h = vi * hk + kh;
                std::memcpy(tmp.data() + (size_t) r * (size_t) cols + (size_t) dst_h * (size_t) dv,
                            mat.data() + (size_t) r * (size_t) cols + (size_t) src_h * (size_t) dv,
                            (size_t) dv * sizeof(float));
            }
        }
    }
    mat.swap(tmp);
}

// ---------------- Miniature Test Geometry ----------------

static LoraModelGeom mini_geom(bool gdn_pair_grouped) {
    LoraModelGeom g;
    g.n_layers = 4;
    g.n_embd = 16;
    g.n_vocab = 24;
    g.n_head = 4;
    g.n_head_kv = 2;
    g.head_dim = 4;
    g.qsa_interval = 4;       // layers 0,1,2 = GDN; layer 3 = QSA
    g.ssm_state_size = 4;     // dk = dv = 4
    g.ssm_k_heads = 4;        // hk = 4 -> q_dim = k_dim = 16
    g.ssm_v_heads = 8;        // hv = 8 -> vpk = 2, v_dim = 32
    g.ssm_conv_channels = 64; // 16 + 16 + 32
    g.ssm_value_dim = 32;
    g.n_expert = 4;
    g.n_ff = 8;
    g.n_ff_shexp = 8;
    g.gdn_pair_grouped = gdn_pair_grouped;
    return g;
}

int main() {
    std::printf("lora_loader_test:\n");
    const fs::path tmp = fs::temp_directory_path() / "strata_lora_loader_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // ---- 1. parse_lora_spec ----
    {
        LoraSpec sp;
        std::string err;
        check(parse_lora_spec("/some/path/adapter.gguf", sp, err) && sp.path == "/some/path/adapter.gguf" && sp.scale == 1.0f,
              "parse_lora_spec: plain path -> scale 1.0");
        check(parse_lora_spec("/some/path/adapter.gguf:0.75", sp, err) && sp.path == "/some/path/adapter.gguf" &&
                  std::fabs(sp.scale - 0.75f) < 1e-6f,
              "parse_lora_spec: path:0.75");
        check(parse_lora_spec("/some/path/adapter.gguf:-0.5", sp, err) && std::fabs(sp.scale + 0.5f) < 1e-6f,
              "parse_lora_spec: path:-0.5");
        check(parse_lora_spec("/some/path/adapter.gguf:0", sp, err) && sp.scale == 0.0f,
              "parse_lora_spec: path:0");
        check(!parse_lora_spec("/some/path/adapter.gguf:nan", sp, err),
              "parse_lora_spec: non-finite scale rejected");
        check(!parse_lora_spec("", sp, err), "parse_lora_spec: empty spec rejected");

        const fs::path colon_file = tmp / "my:adapter.safetensors";
        write_text(colon_file, "x");
        check(parse_lora_spec(colon_file.string(), sp, err) && sp.path == colon_file.string() && sp.scale == 1.0f,
              "parse_lora_spec: existing path containing colon preserved");
        const fs::path real_file = tmp / "existing.gguf";
        write_text(real_file, "x");
        check(!parse_lora_spec(real_file.string() + ":notanum", sp, err),
              "parse_lora_spec: existing_path:invalid_scale rejected");
    }

    // ---- 2. Synthetic PEFT vs GGUF Full Parity (GDN fused+V-perm, QSA, Router, Shared, 3D MoE, lm_head, zero-prune) ----
    const int r1 = 3;
    const float alpha1 = 6.0f;  // scale = alpha / r = 2.0
    const int N = 16, C = 64, V = 32, HV = 8, HK = 4, VPK = 2, DV = 4, E = 4, FF = 8, VOC = 24;

    // Layer 0 (GDN): qkv, z, a, b, out
    const auto a_qkv = make_mat(r1, N, 10), b_qkv = make_mat(C, r1, 11);
    const auto a_z = make_mat(r1, N, 12), b_z = make_mat(V, r1, 13);
    const auto a_a = make_mat(r1, N, 14), b_a = make_mat(HV, r1, 15);
    const auto a_b = make_mat(r1, N, 16), b_b = make_mat(HV, r1, 17);
    const auto a_out = make_mat(r1, V, 18), b_out = make_mat(N, r1, 19);

    // Layer 1: 3D routed-expert down_proj + exact-zero dense tensor (should be pruned!)
    std::vector<float> a_moe((size_t) E * r1 * FF);
    std::vector<float> b_moe_peft((size_t) N * r1 * E);  // PEFT rank-major [N, r, E]
    std::vector<float> b_moe_gguf((size_t) E * N * r1);  // GGUF expert-major [E, N, r]
    for (int e = 0; e < E; ++e) {
        for (int ri = 0; ri < r1; ++ri) {
            for (int k = 0; k < FF; ++k) {
                a_moe[((size_t) e * r1 + ri) * FF + k] = det_val(100 + e, ri * FF + k);
            }
        }
        for (int o = 0; o < N; ++o) {
            for (int ri = 0; ri < r1; ++ri) {
                const float val = det_val(200 + e, o * r1 + ri);
                b_moe_peft[((size_t) o * r1 + ri) * E + e] = val;  // [N, r, E]
                b_moe_gguf[((size_t) e * N + o) * r1 + ri] = val;  // [E, N, r]
            }
        }
    }
    const auto a_zero = make_mat(r1, V, 25);
    const std::vector<float> b_zero((size_t) N * r1, 0.0f);

    // Layer 3 (QSA + Router + Shared + lm_head)
    const auto a_q = make_mat(r1, N, 30), b_q = make_mat(32, r1, 31);  // 2 * n_head * head_dim = 32
    const auto a_k = make_mat(r1, N, 32), b_k = make_mat(8, r1, 33);   // n_head_kv * head_dim = 8
    const auto a_v = make_mat(r1, N, 34), b_v = make_mat(8, r1, 35);
    const auto a_o = make_mat(r1, 16, 36), b_o = make_mat(N, r1, 37);
    const auto a_mg = make_mat(r1, N, 38), b_mg = make_mat(E, r1, 39);
    const auto a_sg = make_mat(r1, N, 40), b_sg = make_mat(FF, r1, 41);
    const auto a_su = make_mat(r1, N, 42), b_su = make_mat(FF, r1, 43);
    const auto a_sd = make_mat(r1, FF, 44), b_sd = make_mat(N, r1, 45);
    const auto a_lm = make_mat(r1, N, 46), b_lm = make_mat(VOC, r1, 47);

    // Write PEFT directory 1
    const fs::path peft1 = tmp / "peft1";
    fs::create_directories(peft1, ec);
    write_text(peft1 / "adapter_config.json",
               "{\"peft_type\":\"LORA\",\"r\":3,\"lora_alpha\":6,\"use_rslora\":false,\"use_dora\":false,"
               "\"fan_in_fan_out\":false,\"bias\":\"none\",\"target_parameters\":[\"mlp.experts.down_proj\"]}");
    const bool w_p1 = write_safetensors(
        peft1 / "adapter_model.safetensors",
        {
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", {r1, N}, a_qkv},
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", {C, r1}, b_qkv},
            {"base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight", {r1, N}, a_z},
            {"base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight", {V, r1}, b_z},
            {"base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight", {r1, N}, a_a},
            {"base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight", {HV, r1}, b_a},
            {"base_model.model.model.layers.0.linear_attn.in_proj_b.lora_A.weight", {r1, N}, a_b},
            {"base_model.model.model.layers.0.linear_attn.in_proj_b.lora_B.weight", {HV, r1}, b_b},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight", {r1, V}, a_out},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight", {N, r1}, b_out},
            // Layer 1: 3D routed experts + all-zero out_proj
            {"base_model.model.model.layers.1.mlp.experts.lora_A.weight", {E * r1, FF}, a_moe},
            {"base_model.model.model.layers.1.mlp.experts.lora_B.weight", {N, r1 * E}, b_moe_peft},
            {"base_model.model.model.layers.1.linear_attn.out_proj.lora_A.weight", {r1, V}, a_zero},
            {"base_model.model.model.layers.1.linear_attn.out_proj.lora_B.weight", {N, r1}, b_zero},
            // Layer 3: QSA + Router + Shared + lm_head
            {"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", {r1, N}, a_q},
            {"base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", {32, r1}, b_q},
            {"base_model.model.model.layers.3.self_attn.k_proj.lora_A.weight", {r1, N}, a_k},
            {"base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight", {8, r1}, b_k},
            {"base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight", {r1, N}, a_v},
            {"base_model.model.model.layers.3.self_attn.v_proj.lora_B.weight", {8, r1}, b_v},
            {"base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight", {r1, 16}, a_o},
            {"base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight", {N, r1}, b_o},
            {"base_model.model.model.layers.3.mlp.gate.lora_A.weight", {r1, N}, a_mg},
            {"base_model.model.model.layers.3.mlp.gate.lora_B.weight", {E, r1}, b_mg},
            {"base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_A.weight", {r1, N}, a_sg},
            {"base_model.model.model.layers.3.mlp.shared_expert.gate_proj.lora_B.weight", {FF, r1}, b_sg},
            {"base_model.model.model.layers.3.mlp.shared_expert.up_proj.lora_A.weight", {r1, N}, a_su},
            {"base_model.model.model.layers.3.mlp.shared_expert.up_proj.lora_B.weight", {FF, r1}, b_su},
            {"base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_A.weight", {r1, FF}, a_sd},
            {"base_model.model.model.layers.3.mlp.shared_expert.down_proj.lora_B.weight", {N, r1}, b_sd},
            {"base_model.model.lm_head.lora_A.weight", {r1, N}, a_lm},
            {"base_model.model.lm_head.lora_B.weight", {VOC, r1}, b_lm},
        });
    check(w_p1, "write synthetic PEFT safetensors");

    // Build equivalent llama.cpp GGUF v3 LoRA (with fused attn_qkv_gate, fused ssm_beta_alpha, and GGUF tiled V-heads!)
    // Note: in llama.cpp convert_lora_to_gguf.py, fused tensors concatenate along rank (2*r1) and pre-multiply B by 2.0
    // because llama.cpp divides by r_full = 2*r1!
    auto b_qkv_g = b_qkv;
    perm_rows_hf_to_gguf(b_qkv_g, r1, 2 * HK * DV, HK, VPK, DV);
    auto b_z_g = b_z;
    perm_rows_hf_to_gguf(b_z_g, r1, 0, HK, VPK, DV);
    auto b_a_g = b_a;
    perm_rows_hf_to_gguf(b_a_g, r1, 0, HK, VPK, 1);
    auto b_b_g = b_b;
    perm_rows_hf_to_gguf(b_b_g, r1, 0, HK, VPK, 1);
    auto a_out_g = a_out;
    perm_cols_hf_to_gguf(a_out_g, r1, V, HK, VPK, DV);

    // Fused attn_qkv_gate: A is [2*r1, N] = vstack(a_qkv, a_z); B is [C+V, 2*r1] block-diag(2*b_qkv_g, 2*b_z_g)
    std::vector<float> a_qkvg((size_t) (2 * r1) * N, 0.0f);
    std::memcpy(a_qkvg.data(), a_qkv.data(), a_qkv.size() * sizeof(float));
    std::memcpy(a_qkvg.data() + a_qkv.size(), a_z.data(), a_z.size() * sizeof(float));
    std::vector<float> b_qkvg((size_t) (C + V) * (2 * r1), 0.0f);
    for (int o = 0; o < C; ++o)
        for (int ri = 0; ri < r1; ++ri) b_qkvg[(size_t) o * (2 * r1) + ri] = 2.0f * b_qkv_g[(size_t) o * r1 + ri];
    for (int o = 0; o < V; ++o)
        for (int ri = 0; ri < r1; ++ri)
            b_qkvg[(size_t) (C + o) * (2 * r1) + (r1 + ri)] = 2.0f * b_z_g[(size_t) o * r1 + ri];

    // Fused ssm_beta_alpha: beta TOP [0..HV), alpha BOTTOM [HV..2*HV); A = vstack(a_b, a_a); B = block-diag(2*b_b_g, 2*b_a_g)
    std::vector<float> a_ba((size_t) (2 * r1) * N, 0.0f);
    std::memcpy(a_ba.data(), a_b.data(), a_b.size() * sizeof(float));
    std::memcpy(a_ba.data() + a_b.size(), a_a.data(), a_a.size() * sizeof(float));
    std::vector<float> b_ba((size_t) (2 * HV) * (2 * r1), 0.0f);
    for (int o = 0; o < HV; ++o)
        for (int ri = 0; ri < r1; ++ri) b_ba[(size_t) o * (2 * r1) + ri] = 2.0f * b_b_g[(size_t) o * r1 + ri];
    for (int o = 0; o < HV; ++o)
        for (int ri = 0; ri < r1; ++ri)
            b_ba[(size_t) (HV + o) * (2 * r1) + (r1 + ri)] = 2.0f * b_a_g[(size_t) o * r1 + ri];

    const fs::path gguf1 = tmp / "lora1.gguf";
    const bool w_g1 = write_gguf_v3(
        gguf1, alpha1,
        {
            {"blk.0.attn_qkv_gate.weight.lora_a", {(uint64_t) N, (uint64_t) (2 * r1)}, a_qkvg},
            {"blk.0.attn_qkv_gate.weight.lora_b", {(uint64_t) (2 * r1), (uint64_t) (C + V)}, b_qkvg},
            {"blk.0.ssm_beta_alpha.weight.lora_a", {(uint64_t) N, (uint64_t) (2 * r1)}, a_ba},
            {"blk.0.ssm_beta_alpha.weight.lora_b", {(uint64_t) (2 * r1), (uint64_t) (2 * HV)}, b_ba},
            {"blk.0.ssm_out.weight.lora_a", {(uint64_t) V, (uint64_t) r1}, a_out_g},
            {"blk.0.ssm_out.weight.lora_b", {(uint64_t) r1, (uint64_t) N}, b_out},
            {"blk.1.ffn_down_exps.weight.lora_a", {(uint64_t) FF, (uint64_t) r1, (uint64_t) E}, a_moe},
            {"blk.1.ffn_down_exps.weight.lora_b", {(uint64_t) r1, (uint64_t) N, (uint64_t) E}, b_moe_gguf},
            {"blk.1.ssm_out.weight.lora_a", {(uint64_t) V, (uint64_t) r1}, a_zero},
            {"blk.1.ssm_out.weight.lora_b", {(uint64_t) r1, (uint64_t) N}, b_zero},
            {"blk.3.attn_q.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_q},
            {"blk.3.attn_q.weight.lora_b", {(uint64_t) r1, 32}, b_q},
            {"blk.3.attn_k.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_k},
            {"blk.3.attn_k.weight.lora_b", {(uint64_t) r1, 8}, b_k},
            {"blk.3.attn_v.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_v},
            {"blk.3.attn_v.weight.lora_b", {(uint64_t) r1, 8}, b_v},
            {"blk.3.attn_output.weight.lora_a", {16, (uint64_t) r1}, a_o},
            {"blk.3.attn_output.weight.lora_b", {(uint64_t) r1, (uint64_t) N}, b_o},
            {"blk.3.ffn_gate_inp.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_mg},
            {"blk.3.ffn_gate_inp.weight.lora_b", {(uint64_t) r1, (uint64_t) E}, b_mg},
            {"blk.3.ffn_gate_shexp.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_sg},
            {"blk.3.ffn_gate_shexp.weight.lora_b", {(uint64_t) r1, (uint64_t) FF}, b_sg},
            {"blk.3.ffn_up_shexp.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_su},
            {"blk.3.ffn_up_shexp.weight.lora_b", {(uint64_t) r1, (uint64_t) FF}, b_su},
            {"blk.3.ffn_down_shexp.weight.lora_a", {(uint64_t) FF, (uint64_t) r1}, a_sd},
            {"blk.3.ffn_down_shexp.weight.lora_b", {(uint64_t) r1, (uint64_t) N}, b_sd},
            {"output.weight.lora_a", {(uint64_t) N, (uint64_t) r1}, a_lm},
            {"output.weight.lora_b", {(uint64_t) r1, (uint64_t) VOC}, b_lm},
        });
    check(w_g1, "write synthetic GGUF v3 LoRA");

    for (bool grouped : {false, true}) {
        const LoraModelGeom g = mini_geom(grouped);
        LoraHostBundle bp, bg;
        std::string sp, sg, ep, eg;
        const bool okp = lora_load_stack({{peft1.string(), 1.0f}}, 1.0f, g, bp, sp, ep);
        const bool okg = lora_load_stack({{gguf1.string(), 1.0f}}, 1.0f, g, bg, sg, eg);
        check(okp && okg, grouped ? "load PEFT & GGUF (gdn_pair_grouped=true)" : "load PEFT & GGUF (gdn_pair_grouped=false)");
        if (!okp) std::fprintf(stderr, "  peft err: %s\n", ep.c_str());
        if (!okg) std::fprintf(stderr, "  gguf err: %s\n", eg.c_str());

        // Zero-pruning check on layer 1 out_proj
        check(!bp.dense_at(1, LoraTarget::kGdnOut).valid() && bp.adapters[0].zero_pruned == 1,
              grouped ? "PEFT exact-zero tensor pruned (grouped=true)" : "PEFT exact-zero tensor pruned (grouped=false)");
        check(!bg.dense_at(1, LoraTarget::kGdnOut).valid() && bg.adapters[0].zero_pruned == 1,
              grouped ? "GGUF exact-zero tensor pruned (grouped=true)" : "GGUF exact-zero tensor pruned (grouped=false)");

        // Block-diagonal rank compaction check on GGUF fused attn_qkv_gate & ssm_beta_alpha
        check(bg.dense_at(0, LoraTarget::kGdnQkv).rank == r1 && bg.dense_at(0, LoraTarget::kGdnZ).rank == r1 &&
                  bg.dense_at(0, LoraTarget::kGdnA).rank == r1 && bg.dense_at(0, LoraTarget::kGdnB).rank == r1,
              grouped ? "GGUF fused GDN rank compacted 2*r -> r (grouped=true)"
                      : "GGUF fused GDN rank compacted 2*r -> r (grouped=false)");

        // Dense parity across ALL 13 targets on layer 0 + layer 3
        float max_dense = 0.0f;
        for (int64_t l : {0, 3}) {
            for (int ti = 0; ti < (int) LoraTarget::kCount; ++ti) {
                const auto t = (LoraTarget) ti;
                const auto& dp = bp.dense_at(l, t);
                const auto& dg = bg.dense_at(l, t);
                if (dp.valid() != dg.valid()) {
                    max_dense = 1e9f;
                    continue;
                }
                if (!dp.valid()) continue;
                max_dense = std::max(max_dense, max_abs_diff(dense_delta(dp), dense_delta(dg)));
            }
        }
        check(max_dense < 1e-5f,
              grouped ? "PEFT vs GGUF delta parity across all 13 dense targets (grouped=true)"
                      : "PEFT vs GGUF delta parity across all 13 dense targets (grouped=false)");

        // lm_head parity
        const float lm_diff = max_abs_diff(dense_delta(bp.lm_head), dense_delta(bg.lm_head));
        check(bp.lm_head.valid() && bg.lm_head.valid() && lm_diff < 1e-5f,
              grouped ? "PEFT vs GGUF lm_head delta parity (grouped=true)"
                      : "PEFT vs GGUF lm_head delta parity (grouped=false)");

        // 3D routed-expert parity across all E=4 experts
        float max_moe = 0.0f;
        for (int e = 0; e < E; ++e) {
            max_moe = std::max(max_moe, max_abs_diff(moe_expert_delta(bp.moe_down[1], e),
                                                     moe_expert_delta(bg.moe_down[1], e)));
        }
        check(bp.moe_down[1].valid() && bg.moe_down[1].valid() && max_moe < 1e-5f,
              grouped ? "PEFT vs GGUF 3D routed-expert down_proj parity (grouped=true)"
                      : "PEFT vs GGUF 3D routed-expert down_proj parity (grouped=false)");
    }

    // ---- 3. Multi-LoRA Stacking (PEFT + GGUF + scale + global_scale + fingerprint + scale=0) ----
    {
        const LoraModelGeom g = mini_geom(false);
        const fs::path peft2 = tmp / "peft2";
        fs::create_directories(peft2, ec);
        // Test use_rslora=true + alpha_pattern + fan_in_fan_out=true
        write_text(peft2 / "adapter_config.json",
                   "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_rslora\":true,\"use_dora\":false,"
                   "\"fan_in_fan_out\":true,\"bias\":\"none\","
                   "\"alpha_pattern\":{\"layers.0.linear_attn.out_proj\":12},"
                   "\"target_parameters\":[\"mlp.experts.down_proj\"]}");
        const int r2 = 4;
        const auto a2_out = make_mat(r2, V, 301), b2_out = make_mat(N, r2, 302);
        const auto a2_moe = make_mat(E * r2, FF, 303), b2_moe = make_mat(N, r2 * E, 304);
        const auto a2_lm = make_mat(r2, N, 305), b2_lm = make_mat(VOC, r2, 306);
        write_safetensors(peft2 / "adapter_model.safetensors", {
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight", {r2, V}, a2_out},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight", {N, r2}, b2_out},
            {"base_model.model.model.layers.1.mlp.experts.lora_A.weight", {E * r2, FF}, a2_moe},
            {"base_model.model.model.layers.1.mlp.experts.lora_B.weight", {N, r2 * E}, b2_moe},
            {"base_model.model.lm_head.lora_A.weight", {r2, N}, a2_lm},
            {"base_model.model.lm_head.lora_B.weight", {VOC, r2}, b2_lm},
        });

        LoraHostBundle b1, b2, b_stack, b_zero_scale, b_stack2;
        std::string s, e;
        const float s1 = 0.7f, s2 = 0.35f, sg = 1.2f;
        const std::vector<LoraSpec> sp1{{gguf1.string(), 1.0f}};
        const std::vector<LoraSpec> sp2{{peft2.string(), 1.0f}};
        const std::vector<LoraSpec> sp_stack{{gguf1.string(), s1}, {peft2.string(), s2}};
        const std::vector<LoraSpec> sp_zero{{gguf1.string(), 0.0f}};
        const bool ok1 = lora_load_stack(sp1, 1.0f, g, b1, s, e);
        check(ok1, "stack: load adapter 1 (GGUF)");
        const bool ok2 = lora_load_stack(sp2, 1.0f, g, b2, s, e);
        check(ok2, "stack: load adapter 2 (PEFT rsLoRA+alpha_pattern)");
        const bool oks = lora_load_stack(sp_stack, sg, g, b_stack, s, e);
        check(oks, "stack: load GGUF + PEFT stacked");

        // Verify stacked rank == r1 + r2 on overlapping targets
        check(oks && b_stack.dense_at(0, LoraTarget::kGdnOut).rank == r1 + r2 &&
                  b_stack.moe_down[1].rank == r1 + r2 && b_stack.lm_head.rank == r1 + r2,
              "stack: concatenated ranks equal r1 + r2 across dense, 3D MoE, and lm_head");

        // Verify exact linearity: delta_stack == sg * (s1 * delta_1 + s2 * delta_2)
        auto verify_lin = [&](const std::vector<float>& d1, const std::vector<float>& d2,
                              const std::vector<float>& ds) -> float {
            std::vector<float> ref(ds.size());
            for (size_t i = 0; i < ds.size(); ++i) ref[i] = sg * (s1 * d1[i] + s2 * d2[i]);
            return max_abs_diff(ref, ds);
        };
        if (ok1 && ok2 && oks) {
            check(verify_lin(dense_delta(b1.dense_at(0, LoraTarget::kGdnOut)),
                             dense_delta(b2.dense_at(0, LoraTarget::kGdnOut)),
                             dense_delta(b_stack.dense_at(0, LoraTarget::kGdnOut))) < 1e-5f,
                  "stack: dense out_proj linearity exact (< 1e-5)");
            check(verify_lin(dense_delta(b1.lm_head), dense_delta(b2.lm_head), dense_delta(b_stack.lm_head)) < 1e-5f,
                  "stack: lm_head linearity exact (< 1e-5)");
            float moe_lin = 0.0f;
            for (int ex = 0; ex < E; ++ex) {
                moe_lin = std::max(moe_lin, verify_lin(moe_expert_delta(b1.moe_down[1], ex),
                                                       moe_expert_delta(b2.moe_down[1], ex),
                                                       moe_expert_delta(b_stack.moe_down[1], ex)));
            }
            check(moe_lin < 1e-5f, "stack: 3D routed-expert down_proj linearity exact (< 1e-5)");

            // Verify rsLoRA + alpha_pattern scale on peft2: alpha=12, r=4 -> 12 / sqrt(4) = 6.0 (vs default 8 / sqrt(4) = 4.0)
            const float ratio_lm = b2.lm_head.b_eff[0] / b2_lm[0];
            const float ratio_out = b2.dense_at(0, LoraTarget::kGdnOut).b_eff[0] / b2_out[0];
            check(std::fabs(ratio_lm - 4.0f) < 1e-5f && std::fabs(ratio_out - 6.0f) < 1e-5f,
                  "PEFT use_rslora + alpha_pattern scaling exact");
        }

        // Fingerprint determinism and scale sensitivity
        const bool oks2 = lora_load_stack(sp_stack, sg, g, b_stack2, s, e);
        check(oks2 && b_stack.fingerprint != 0 && b_stack.fingerprint == b_stack2.fingerprint,
              "fingerprint: deterministic non-zero across reloads");
        check(b_stack.fingerprint != b1.fingerprint && b_stack.fingerprint != b2.fingerprint,
              "fingerprint: distinct across adapter stacks");

        // scale=0 yields empty bundle
        const bool okz = lora_load_stack(sp_zero, 1.0f, g, b_zero_scale, s, e);
        check(okz && b_zero_scale.empty() && b_zero_scale.fingerprint == 0,
              "scale=0 produces empty bundle with zero fingerprint");
    }

    // ---- 4. Unsupported Config & Shape Rejection ----
    {
        const LoraModelGeom g = mini_geom(false);
        std::string s, e;
        LoraHostBundle b;
        const fs::path bad_dora = tmp / "bad_dora";
        fs::create_directories(bad_dora, ec);
        write_text(bad_dora / "adapter_config.json", "{\"r\":2,\"lora_alpha\":2,\"use_dora\":true}");
        write_safetensors(bad_dora / "adapter_model.safetensors", {});
        check(!lora_load_stack({{bad_dora.string(), 1.0f}}, 1.0f, g, b, s, e), "reject use_dora=true");

        const fs::path bad_bias = tmp / "bad_bias";
        fs::create_directories(bad_bias, ec);
        write_text(bad_bias / "adapter_config.json", "{\"r\":2,\"lora_alpha\":2,\"lora_bias\":true}");
        write_safetensors(bad_bias / "adapter_model.safetensors", {});
        check(!lora_load_stack({{bad_bias.string(), 1.0f}}, 1.0f, g, b, s, e), "reject lora_bias=true");

        const fs::path bad_shape = tmp / "bad_shape";
        fs::create_directories(bad_shape, ec);
        write_text(bad_shape / "adapter_config.json", "{\"r\":2,\"lora_alpha\":2}");
        write_safetensors(bad_shape / "adapter_model.safetensors", {
            {"base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight", {2, 99}, make_mat(2, 99, 1)},
            {"base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight", {N, 2}, make_mat(N, 2, 2)},
        });
        check(!lora_load_stack({{bad_shape.string(), 1.0f}}, 1.0f, g, b, s, e), "reject mismatched tensor shape");
    }

    // ---- 5. Real Downloaded Qwen4-35B-A3B LoRAs (if present on this machine) ----
    const fs::path real_dir = "/mnt/games/strata-qwen4/loras";
    if (fs::exists(real_dir / "jamesarslan-v5/adapter_model.safetensors") &&
        fs::exists(real_dir / "jamesarslan-v5/Qwen4-35B-A3B-Pi-Agent-v5-LoRA-F16.gguf")) {
        std::printf("  [real Qwen4-35B-A3B LoRA checks]\n");
        LoraModelGeom q4;  // default LoraModelGeom IS Qwen4-35B-A3B (gdn_pair_grouped=false)!
        std::string s1, s2, e1, e2;

        // jamesarslan-v5: PEFT vs F16 GGUF
        LoraHostBundle bp, bg;
        const bool okp = lora_load_stack({{(real_dir / "jamesarslan-v5").string(), 1.0f}}, 1.0f, q4, bp, s1, e1);
        const bool okg = lora_load_stack(
            {{(real_dir / "jamesarslan-v5/Qwen4-35B-A3B-Pi-Agent-v5-LoRA-F16.gguf").string(), 1.0f}}, 1.0f, q4, bg, s2, e2);
        check(okp && okg, "real jamesarslan-v5: load PEFT & F16 GGUF");
        if (okp && okg) {
            const float d_qkv = max_abs_diff(dense_delta(bp.dense_at(0, LoraTarget::kGdnQkv)),
                                             dense_delta(bg.dense_at(0, LoraTarget::kGdnQkv)));
            const float d_out = max_abs_diff(dense_delta(bp.dense_at(0, LoraTarget::kGdnOut)),
                                             dense_delta(bg.dense_at(0, LoraTarget::kGdnOut)));
            const float d_q = max_abs_diff(dense_delta(bp.dense_at(3, LoraTarget::kQsaQ)),
                                           dense_delta(bg.dense_at(3, LoraTarget::kQsaQ)));
            const float d_sd = max_abs_diff(dense_delta(bp.dense_at(3, LoraTarget::kShDown)),
                                            dense_delta(bg.dense_at(3, LoraTarget::kShDown)));
            check(d_qkv < 1e-4f && d_out < 1e-4f && d_q < 1e-4f && d_sd < 1e-4f,
                  "real jamesarslan-v5: PEFT vs F16 GGUF delta parity (< 1e-4)");
        }

        // rockerboo-v2-t38: PEFT vs F32 GGUF + zero-pruning of layers 0..19
        if (fs::exists(real_dir / "rockerboo-v2-t38/Qwen4-35B-A3B-heretic-ara-v2-t38-lora-f32.gguf")) {
            LoraHostBundle rp, rg;
            const bool okrp = lora_load_stack({{(real_dir / "rockerboo-v2-t38").string(), 1.0f}}, 1.0f, q4, rp, s1, e1);
            const bool okrg = lora_load_stack(
                {{(real_dir / "rockerboo-v2-t38/Qwen4-35B-A3B-heretic-ara-v2-t38-lora-f32.gguf").string(), 1.0f}}, 1.0f,
                q4, rg, s2, e2);
            check(okrp && okrg, "real rockerboo-v2-t38: load PEFT & F32 GGUF");
            if (okrp && okrg) {
                check(!rp.dense_at(0, LoraTarget::kGdnOut).valid() && rp.dense_at(25, LoraTarget::kGdnOut).valid(),
                      "real rockerboo-v2-t38: exact-zero layer 0 pruned, layer 25 active");
                const float d25 = max_abs_diff(dense_delta(rp.dense_at(25, LoraTarget::kGdnOut)),
                                               dense_delta(rg.dense_at(25, LoraTarget::kGdnOut)));
                check(d25 < 1e-5f, "real rockerboo-v2-t38: PEFT vs F32 GGUF layer 25 delta parity (< 1e-5)");
            }
        }

        // atomicchat: PEFT vs GGUF
        if (fs::exists(real_dir / "atomicchat/adapter.gguf")) {
            LoraHostBundle ap, ag;
            const bool okap = lora_load_stack({{(real_dir / "atomicchat").string(), 1.0f}}, 1.0f, q4, ap, s1, e1);
            const bool okag = lora_load_stack({{(real_dir / "atomicchat/adapter.gguf").string(), 1.0f}}, 1.0f, q4, ag, s2, e2);
            check(okap && okag && ap.total_dense_hooks == ag.total_dense_hooks && ap.total_dense_hooks > 0,
                  "real atomicchat: load PEFT & GGUF");
            if (okap && okag) {
                float mx = 0.0f;
                for (int64_t l = 0; l < q4.n_layers; ++l) {
                    for (int ti = 0; ti < (int) LoraTarget::kCount; ++ti) {
                        const auto& dp = ap.dense_at(l, (LoraTarget) ti);
                        const auto& dg = ag.dense_at(l, (LoraTarget) ti);
                        if (dp.valid() != dg.valid()) mx = 1e9f;
                        else if (dp.valid()) mx = std::max(mx, max_abs_diff(dense_delta(dp), dense_delta(dg)));
                    }
                }
                check(mx < 1e-4f, "real atomicchat: PEFT vs GGUF delta parity across all layers (< 1e-4)");
            }
        }

        // nchapman-heretic: PEFT vs GGUF (dense + 3D routed experts on layers 9..39 = 31 layers!)
        if (fs::exists(real_dir / "nchapman-heretic/Qwen4-35B-A3B-Heretic-LoRA.gguf")) {
            LoraHostBundle np, ng;
            const bool oknp = lora_load_stack({{(real_dir / "nchapman-heretic").string(), 1.0f}}, 1.0f, q4, np, s1, e1);
            const bool okng = lora_load_stack(
                {{(real_dir / "nchapman-heretic/Qwen4-35B-A3B-Heretic-LoRA.gguf").string(), 1.0f}}, 1.0f, q4, ng, s2, e2);
            check(oknp && okng, "real nchapman-heretic: load PEFT & GGUF");
            if (oknp && okng) {
                const float d_out = max_abs_diff(dense_delta(np.dense_at(10, LoraTarget::kGdnOut)),
                                                 dense_delta(ng.dense_at(10, LoraTarget::kGdnOut)));
                const float d_e0 = max_abs_diff(moe_expert_delta(np.moe_down[10], 0),
                                                moe_expert_delta(ng.moe_down[10], 0));
                const float d_e127 = max_abs_diff(moe_expert_delta(np.moe_down[10], 127),
                                                  moe_expert_delta(ng.moe_down[10], 127));
                check(np.total_moe_down_layers == 31 && ng.total_moe_down_layers == 31 &&
                          d_out < 1e-5f && d_e0 < 1e-5f && d_e127 < 1e-5f,
                      "real nchapman-heretic: PEFT vs GGUF dense + 3D MoE parity (< 1e-5)");
            }
        }

        // Stack jamesarslan-v5 + openuncensored (layers 8..33 = 26 MoE layers)
        if (fs::exists(real_dir / "openuncensored/adapter_model.safetensors")) {
            LoraHostBundle st;
            const bool okst = lora_load_stack(
                {{(real_dir / "jamesarslan-v5").string(), 1.0f}, {(real_dir / "openuncensored").string(), 1.0f}},
                1.0f, q4, st, s1, e1);
            check(okst && st.total_moe_down_layers == 26 && st.max_dense_rank >= 10,
                  "real stack: jamesarslan-v5 + openuncensored loaded & rank-stacked");
        }
    }

    fs::remove_all(tmp, ec);
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
