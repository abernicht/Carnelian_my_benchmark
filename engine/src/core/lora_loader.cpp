// src/core/lora_loader.cpp - PEFT (.safetensors) & llama.cpp (.gguf) LoRA loader, normalizer, and rank-axis stacker.
#include "strata/core/lora_loader.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

const char* lora_target_name(LoraTarget t) {
    switch (t) {
        case LoraTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoraTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoraTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoraTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoraTarget::kGdnOut: return "linear_attn.out_proj";
        case LoraTarget::kQsaQ: return "self_attn.q_proj";
        case LoraTarget::kQsaK: return "self_attn.k_proj";
        case LoraTarget::kQsaV: return "self_attn.v_proj";
        case LoraTarget::kQsaO: return "self_attn.o_proj";
        case LoraTarget::kMoeGate: return "mlp.gate";
        case LoraTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoraTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoraTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "unknown";
    }
}

bool parse_lora_spec(const std::string& raw, LoraSpec& out, std::string& err) {
    if (raw.empty()) {
        err = "lora: empty --lora specification";
        return false;
    }
    out = LoraSpec{};
    std::error_code ec;
    if (std::filesystem::exists(raw, ec)) {
        out.path = raw;
        out.scale = 1.0f;
        return true;
    }
    const size_t sep = raw.find_last_of("/\\");
    const size_t colon = raw.rfind(':');
    if (colon != std::string::npos && (sep == std::string::npos || colon > sep) && colon > 0 &&
        colon + 1 < raw.size()) {
        const std::string sstr = raw.substr(colon + 1);
        char* endp = nullptr;
        const float sc = std::strtof(sstr.c_str(), &endp);
        if (endp != sstr.c_str() && *endp == '\0') {
            if (!std::isfinite(sc)) {
                err = "lora: non-finite scale in --lora '" + raw + "'";
                return false;
            }
            out.path = raw.substr(0, colon);
            out.scale = sc;
            return true;
        }
        const std::string prefix = raw.substr(0, colon);
        if (!prefix.empty() && std::filesystem::exists(prefix, ec)) {
            err = "lora: invalid scale '" + sstr + "' in --lora '" + raw + "'";
            return false;
        }
    }
    out.path = raw;
    out.scale = 1.0f;
    return true;
}

namespace {

// ================================ Minimal JSON Parser ================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (end - p < 5) return false;
                        unsigned cp = 0;
                        for (int i = 1; i <= 4; ++i) {
                            const char c = p[i];
                            cp <<= 4;
                            if (c >= '0' && c <= '9') cp |= (unsigned) (c - '0');
                            else if (c >= 'a' && c <= 'f') cp |= (unsigned) (10 + c - 'a');
                            else if (c >= 'A' && c <= 'F') cp |= (unsigned) (10 + c - 'A');
                            else return false;
                        }
                        if (cp < 0x80) out.push_back((char) cp);
                        else out.push_back('?');
                        p += 4;
                        break;
                    }
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

// ================================ Tensor Container & I/O ================================

struct RawTensor {
    std::vector<int64_t> shape;  ///< row-major dimensions
    std::vector<float> data;
};

bool load_safetensors(const std::string& path, std::map<std::string, RawTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "lora: cannot open safetensors file '" + path + "'";
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (256ull << 20)) {
        err = "lora: invalid safetensors header length in '" + path + "'";
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) {
        err = "lora: truncated safetensors header in '" + path + "'";
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse safetensors JSON header in '" + path + "'";
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__" || val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_dt->second.type != JsonVal::kStr || it_sh->second.type != JsonVal::kArr ||
            it_of->second.type != JsonVal::kArr || it_of->second.arr.size() != 2) {
            err = "lora: malformed safetensors entry '" + name + "' in '" + path + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) {
            err = "lora: invalid data offsets for '" + name + "'";
            return false;
        }
        const uint64_t nbytes = off1 - off0;
        RawTensor rt;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            if (dim < 0) { err = "lora: negative dim in '" + name + "'"; return false; }
            rt.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        if (nbytes > 0) f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) {
            err = "lora: truncated tensor data for '" + name + "' in '" + path + "'";
            return false;
        }
        rt.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "lora: F32 byte size mismatch for '" + name + "'"; return false; }
            if (nbytes > 0) std::memcpy(rt.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "lora: BF16 byte size mismatch for '" + name + "'"; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) rt.data[(size_t) i] = strata::kernels::f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "lora: F16 byte size mismatch for '" + name + "'"; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) rt.data[(size_t) i] = strata::kernels::f32_from_f16(src[i]);
        } else {
            err = "lora: unsupported safetensors dtype '" + dtype + "' for '" + name + "'";
            return false;
        }
        out.emplace(name, std::move(rt));
    }
    return true;
}

struct GgufReader {
    std::ifstream& f;
    bool ok = true;

    template <class T>
    T rd() {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        if (!f) ok = false;
        return v;
    }

    std::string rd_str() {
        const uint64_t n = rd<uint64_t>();
        if (!ok || n > (64ull << 20)) { ok = false; return {}; }
        std::string s((size_t) n, '\0');
        if (n > 0) f.read(s.data(), (std::streamsize) n);
        if (!f) ok = false;
        return s;
    }

    void skip_val(uint32_t t, float* out_f = nullptr, uint64_t* out_u = nullptr, std::string* out_s = nullptr) {
        switch (t) {
            case 0: { auto v = rd<uint8_t>(); if (out_u) *out_u = v; if (out_f) *out_f = (float) v; break; }
            case 1: { auto v = rd<int8_t>(); if (out_f) *out_f = (float) v; break; }
            case 2: { auto v = rd<uint16_t>(); if (out_u) *out_u = v; if (out_f) *out_f = (float) v; break; }
            case 3: { auto v = rd<int16_t>(); if (out_f) *out_f = (float) v; break; }
            case 4: { auto v = rd<uint32_t>(); if (out_u) *out_u = v; if (out_f) *out_f = (float) v; break; }
            case 5: { auto v = rd<int32_t>(); if (out_u && v >= 0) *out_u = (uint64_t) v; if (out_f) *out_f = (float) v; break; }
            case 6: { auto v = rd<float>(); if (out_f) *out_f = v; break; }
            case 7: { (void) rd<uint8_t>(); break; }
            case 8: { std::string s = rd_str(); if (out_s) *out_s = std::move(s); break; }
            case 9: {
                const uint32_t et = rd<uint32_t>();
                const uint64_t cnt = rd<uint64_t>();
                if (!ok || cnt > (64ull << 20)) { ok = false; return; }
                for (uint64_t i = 0; i < cnt && ok; ++i) skip_val(et);
                break;
            }
            case 10: { auto v = rd<uint64_t>(); if (out_u) *out_u = v; if (out_f) *out_f = (float) v; break; }
            case 11: { auto v = rd<int64_t>(); if (out_u && v >= 0) *out_u = (uint64_t) v; if (out_f) *out_f = (float) v; break; }
            case 12: { auto v = rd<double>(); if (out_f) *out_f = (float) v; break; }
            default: ok = false; break;
        }
    }
};

bool load_gguf_lora(const std::string& path, std::map<std::string, RawTensor>& out, float& alpha_out,
                    bool& has_alpha_out, std::string& err) {
    alpha_out = 0.0f;
    has_alpha_out = false;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "lora: cannot open GGUF file '" + path + "'";
        return false;
    }
    char magic[4] = {};
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "GGUF", 4) != 0) {
        err = "lora: invalid GGUF magic in '" + path + "'";
        return false;
    }
    GgufReader r{f};
    const uint32_t ver = r.rd<uint32_t>();
    if (!r.ok || (ver != 2 && ver != 3)) {
        err = "lora: unsupported GGUF version " + std::to_string(ver) + " in '" + path + "'";
        return false;
    }
    const uint64_t n_tensors = r.rd<uint64_t>();
    const uint64_t n_kv = r.rd<uint64_t>();
    if (!r.ok || n_tensors > 1000000ull || n_kv > 1000000ull) {
        err = "lora: corrupted GGUF header counts in '" + path + "'";
        return false;
    }

    uint64_t alignment = 32;
    std::string adapter_type;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string k = r.rd_str();
        const uint32_t vt = r.rd<uint32_t>();
        if (!r.ok) { err = "lora: truncated GGUF metadata in '" + path + "'"; return false; }
        if (k == "adapter.lora.alpha") {
            float a = 0.0f;
            r.skip_val(vt, &a, nullptr, nullptr);
            if (!r.ok) { err = "lora: failed to read adapter.lora.alpha in '" + path + "'"; return false; }
            alpha_out = a;
            has_alpha_out = true;
        } else if (k == "general.alignment") {
            uint64_t al = 32;
            r.skip_val(vt, nullptr, &al, nullptr);
            if (al > 0) alignment = al;
        } else if (k == "adapter.type") {
            r.skip_val(vt, nullptr, nullptr, &adapter_type);
        } else {
            r.skip_val(vt);
        }
        if (!r.ok) { err = "lora: malformed GGUF metadata value for '" + k + "' in '" + path + "'"; return false; }
    }
    if (!adapter_type.empty() && adapter_type != "lora") {
        err = "lora: GGUF adapter.type is '" + adapter_type + "', expected 'lora' in '" + path + "'";
        return false;
    }

    struct Meta {
        std::string name;
        std::vector<int64_t> dims;  // GGUF col-major dims[0..nd-1]
        uint32_t ttype = 0;
        uint64_t offset = 0;
    };
    std::vector<Meta> metas;
    metas.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Meta m;
        m.name = r.rd_str();
        const uint32_t nd = r.rd<uint32_t>();
        if (!r.ok || nd == 0 || nd > 4) {
            err = "lora: invalid GGUF tensor ndims for '" + m.name + "'";
            return false;
        }
        m.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) m.dims[d] = (int64_t) r.rd<uint64_t>();
        m.ttype = r.rd<uint32_t>();
        m.offset = r.rd<uint64_t>();
        if (!r.ok) { err = "lora: truncated GGUF tensor table in '" + path + "'"; return false; }
        metas.push_back(std::move(m));
    }

    const uint64_t cur_pos = (uint64_t) f.tellg();
    const uint64_t data_base = ((cur_pos + alignment - 1ull) / alignment) * alignment;

    std::vector<uint8_t> raw;
    for (const auto& m : metas) {
        uint64_t nelem = 1;
        RawTensor rt;
        // Reverse GGUF col-major dims to row-major shape.
        rt.shape.reserve(m.dims.size());
        for (size_t i = m.dims.size(); i-- > 0;) {
            if (m.dims[i] <= 0) { err = "lora: invalid GGUF dim in '" + m.name + "'"; return false; }
            rt.shape.push_back(m.dims[i]);
            nelem *= (uint64_t) m.dims[i];
        }
        uint64_t elem_bytes = 0;
        if (m.ttype == 0) elem_bytes = 4;        // GGML_TYPE_F32
        else if (m.ttype == 1) elem_bytes = 2;   // GGML_TYPE_F16
        else if (m.ttype == 30) elem_bytes = 2;  // GGML_TYPE_BF16
        else {
            err = "lora: unsupported GGUF tensor type " + std::to_string(m.ttype) + " for '" + m.name +
                  "' (expected F32=0, F16=1, or BF16=30)";
            return false;
        }
        const uint64_t nbytes = nelem * elem_bytes;
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + m.offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) {
            err = "lora: truncated GGUF tensor data for '" + m.name + "' in '" + path + "'";
            return false;
        }
        rt.data.resize((size_t) nelem);
        if (m.ttype == 0) {
            std::memcpy(rt.data.data(), raw.data(), (size_t) nbytes);
        } else if (m.ttype == 1) {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) rt.data[(size_t) i] = strata::kernels::f32_from_f16(src[i]);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) rt.data[(size_t) i] = strata::kernels::f32_from_bf16(src[i]);
        }
        out.emplace(m.name, std::move(rt));
    }
    return true;
}

// ================================ Math & Permutation Helpers ================================

bool is_all_zero(const std::vector<float>& v) {
    for (float x : v) {
        if (x != 0.0f) return false;
    }
    return true;
}

// Permute rows in range [row_off, row_off + n_heads * chunk_rows) of a [total_rows, cols] matrix.
// If `hf_to_gguf == true`:  HF [h_k, v_per_k] -> GGUF [v_per_k, h_k]: dst_h = (src_h % v_per_k) * h_k + (src_h / v_per_k)
// If `hf_to_gguf == false`: GGUF [v_per_k, h_k] -> HF [h_k, v_per_k]: dst_h = (src_h % h_k) * v_per_k + (src_h / h_k)
void permute_vheads_rows(std::vector<float>& mat, int cols, int row_off, int h_k, int h_v, int chunk_rows,
                         bool hf_to_gguf) {
    if (h_k <= 0 || h_v <= h_k || (h_v % h_k) != 0) return;
    const int v_per_k = h_v / h_k;
    const size_t chunk_elems = (size_t) chunk_rows * (size_t) cols;
    std::vector<float> tmp((size_t) h_v * chunk_elems);
    const float* base = mat.data() + (size_t) row_off * (size_t) cols;
    for (int sh = 0; sh < h_v; ++sh) {
        const int dh = hf_to_gguf ? ((sh % v_per_k) * h_k + (sh / v_per_k)) : ((sh % h_k) * v_per_k + (sh / h_k));
        std::memcpy(tmp.data() + (size_t) dh * chunk_elems, base + (size_t) sh * chunk_elems,
                    chunk_elems * sizeof(float));
    }
    std::memcpy(mat.data() + (size_t) row_off * (size_t) cols, tmp.data(), tmp.size() * sizeof(float));
}

// Permute columns [0, h_v * chunk_cols) of a [rows, cols] matrix (for linear_attn.out_proj.lora_A).
void permute_vheads_cols(std::vector<float>& mat, int rows, int cols, int h_k, int h_v, int chunk_cols,
                         bool hf_to_gguf) {
    if (h_k <= 0 || h_v <= h_k || (h_v % h_k) != 0) return;
    const int v_per_k = h_v / h_k;
    std::vector<float> row_tmp((size_t) h_v * (size_t) chunk_cols);
    for (int r = 0; r < rows; ++r) {
        float* row = mat.data() + (size_t) r * (size_t) cols;
        for (int sh = 0; sh < h_v; ++sh) {
            const int dh = hf_to_gguf ? ((sh % v_per_k) * h_k + (sh / v_per_k)) : ((sh % h_k) * v_per_k + (sh / h_k));
            std::memcpy(row_tmp.data() + (size_t) dh * (size_t) chunk_cols, row + (size_t) sh * (size_t) chunk_cols,
                        (size_t) chunk_cols * sizeof(float));
        }
        std::memcpy(row, row_tmp.data(), row_tmp.size() * sizeof(float));
    }
}

void apply_gdn_vhead_perm_if_needed(LoraTarget tgt, std::vector<float>& a, std::vector<float>& b, int rank,
                                    int in_dim, int out_dim, const LoraModelGeom& geom, bool is_peft) {
    // PEFT tensors are in HF grouped order; GGUF tensors are in GGUF tiled order.
    if (is_peft == geom.gdn_pair_grouped) return;
    const bool hf_to_gguf = is_peft;  // PEFT -> GGUF engine when !gdn_pair_grouped; else GGUF -> HF engine
    const int hk = (int) geom.ssm_k_heads;
    const int hv = (int) geom.ssm_v_heads;
    const int S = (int) geom.ssm_state_size;
    switch (tgt) {
        case LoraTarget::kGdnQkv: {
            const int v_off = 2 * hk * S;
            if (v_off + hv * S <= out_dim) permute_vheads_rows(b, rank, v_off, hk, hv, S, hf_to_gguf);
            break;
        }
        case LoraTarget::kGdnZ:
            if (hv * S == out_dim) permute_vheads_rows(b, rank, 0, hk, hv, S, hf_to_gguf);
            break;
        case LoraTarget::kGdnA:
        case LoraTarget::kGdnB:
            if (hv == out_dim) permute_vheads_rows(b, rank, 0, hk, hv, 1, hf_to_gguf);
            break;
        case LoraTarget::kGdnOut:
            if (hv * S == in_dim) permute_vheads_cols(a, rank, in_dim, hk, hv, S, hf_to_gguf);
            break;
        default: break;
    }
}

bool expected_dense_dims(LoraTarget tgt, const LoraModelGeom& g, int& in_dim, int& out_dim) {
    switch (tgt) {
        case LoraTarget::kGdnQkv: in_dim = (int) g.n_embd; out_dim = (int) g.ssm_conv_channels; return true;
        case LoraTarget::kGdnZ:   in_dim = (int) g.n_embd; out_dim = (int) g.ssm_value_dim; return true;
        case LoraTarget::kGdnA:   in_dim = (int) g.n_embd; out_dim = (int) g.ssm_v_heads; return true;
        case LoraTarget::kGdnB:   in_dim = (int) g.n_embd; out_dim = (int) g.ssm_v_heads; return true;
        case LoraTarget::kGdnOut: in_dim = (int) g.ssm_value_dim; out_dim = (int) g.n_embd; return true;
        case LoraTarget::kQsaQ:   in_dim = (int) g.n_embd; out_dim = (int) (g.n_head * 2 * g.head_dim); return true;
        case LoraTarget::kQsaK:   in_dim = (int) g.n_embd; out_dim = (int) (g.n_head_kv * g.head_dim); return true;
        case LoraTarget::kQsaV:   in_dim = (int) g.n_embd; out_dim = (int) (g.n_head_kv * g.head_dim); return true;
        case LoraTarget::kQsaO:   in_dim = (int) (g.n_head * g.head_dim); out_dim = (int) g.n_embd; return true;
        case LoraTarget::kMoeGate: in_dim = (int) g.n_embd; out_dim = (int) g.n_expert; return true;
        case LoraTarget::kShGate: in_dim = (int) g.n_embd; out_dim = (int) g.n_ff_shexp; return true;
        case LoraTarget::kShUp:   in_dim = (int) g.n_embd; out_dim = (int) g.n_ff_shexp; return true;
        case LoraTarget::kShDown: in_dim = (int) g.n_ff_shexp; out_dim = (int) g.n_embd; return true;
        default: return false;
    }
}

bool is_qsa_layer_geom(const LoraModelGeom& g, int64_t l) {
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    return (l % I) == (I - 1);
}

// Append (a [r, in], eff_scale * b [out, r]) onto stacked dst along the rank axis.
void append_dense_stack(LoraDenseHost& dst, const std::vector<float>& a, const std::vector<float>& b, int rank,
                        int in_dim, int out_dim, float eff_scale) {
    if (dst.rank == 0) {
        dst.in_dim = in_dim;
        dst.out_dim = out_dim;
        dst.rank = rank;
        dst.a = a;
        dst.b_eff.resize((size_t) out_dim * (size_t) rank);
        for (size_t i = 0; i < dst.b_eff.size(); ++i) dst.b_eff[i] = b[i] * eff_scale;
        return;
    }
    const int old_r = dst.rank;
    const int new_r = old_r + rank;
    // A: vertical stack [old_r + rank, in_dim]
    dst.a.insert(dst.a.end(), a.begin(), a.end());
    // B_eff: horizontal stack [out_dim, old_r + rank]
    std::vector<float> new_b((size_t) out_dim * (size_t) new_r);
    for (int o = 0; o < out_dim; ++o) {
        float* dr = new_b.data() + (size_t) o * (size_t) new_r;
        const float* ob = dst.b_eff.data() + (size_t) o * (size_t) old_r;
        const float* nb = b.data() + (size_t) o * (size_t) rank;
        std::memcpy(dr, ob, (size_t) old_r * sizeof(float));
        for (int ri = 0; ri < rank; ++ri) dr[old_r + ri] = nb[ri] * eff_scale;
    }
    dst.b_eff = std::move(new_b);
    dst.rank = new_r;
}

// Append 3D routed-expert LoRA (a [E, r, n_ff], eff_scale * b [E, n_embd, r]) along rank axis.
void append_moe_down_stack(LoraMoeDownHost& dst, const std::vector<float>& a, const std::vector<float>& b, int rank,
                           int n_expert, int n_ff, int n_embd, float eff_scale) {
    if (dst.rank == 0) {
        dst.n_expert = n_expert;
        dst.n_ff = n_ff;
        dst.n_embd = n_embd;
        dst.rank = rank;
        dst.a = a;
        dst.b_eff.resize(b.size());
        for (size_t i = 0; i < b.size(); ++i) dst.b_eff[i] = b[i] * eff_scale;
        return;
    }
    const int old_r = dst.rank;
    const int new_r = old_r + rank;
    std::vector<float> new_a((size_t) n_expert * (size_t) new_r * (size_t) n_ff);
    std::vector<float> new_b((size_t) n_expert * (size_t) n_embd * (size_t) new_r);
    for (int e = 0; e < n_expert; ++e) {
        // A[e]: [old_r + rank, n_ff]
        float* da = new_a.data() + (size_t) e * (size_t) new_r * (size_t) n_ff;
        const float* oa = dst.a.data() + (size_t) e * (size_t) old_r * (size_t) n_ff;
        const float* na = a.data() + (size_t) e * (size_t) rank * (size_t) n_ff;
        std::memcpy(da, oa, (size_t) old_r * (size_t) n_ff * sizeof(float));
        std::memcpy(da + (size_t) old_r * (size_t) n_ff, na, (size_t) rank * (size_t) n_ff * sizeof(float));
        // B_eff[e]: [n_embd, old_r + rank]
        for (int o = 0; o < n_embd; ++o) {
            float* db = new_b.data() + ((size_t) e * (size_t) n_embd + (size_t) o) * (size_t) new_r;
            const float* ob = dst.b_eff.data() + ((size_t) e * (size_t) n_embd + (size_t) o) * (size_t) old_r;
            const float* nb = b.data() + ((size_t) e * (size_t) n_embd + (size_t) o) * (size_t) rank;
            std::memcpy(db, ob, (size_t) old_r * sizeof(float));
            for (int ri = 0; ri < rank; ++ri) db[old_r + ri] = nb[ri] * eff_scale;
        }
    }
    dst.a = std::move(new_a);
    dst.b_eff = std::move(new_b);
    dst.rank = new_r;
}

void record_skipped(LoraAdapterInfo& info, const std::string& name) {
    ++info.skipped_tensors;
    if (info.skipped_examples.size() < 4) info.skipped_examples.push_back(name);
}

// ================================ PEFT Adapter Loader ================================

struct PeftConfig {
    bool present = false;
    int r = 0;
    float alpha = 0.0f;
    bool has_alpha = false;
    bool use_rslora = false;
    bool fan_in_fan_out = false;
    std::map<std::string, float> alpha_pattern;
    std::map<std::string, int> rank_pattern;
    std::vector<std::string> target_parameters;
};

bool load_peft_config(const std::filesystem::path& cfg_path, PeftConfig& cfg, std::string& err) {
    std::error_code ec;
    if (!std::filesystem::exists(cfg_path, ec)) return true;
    std::ifstream jf(cfg_path);
    if (!jf) {
        err = "lora: cannot open '" + cfg_path.string() + "'";
        return false;
    }
    std::string txt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse JSON in '" + cfg_path.string() + "'";
        return false;
    }
    cfg.present = true;
    auto get_bool = [&](const char* k, bool& dst) {
        auto it = root.obj.find(k);
        if (it != root.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
    };
    bool use_dora = false;
    bool lora_bias = false;
    get_bool("use_dora", use_dora);
    get_bool("lora_bias", lora_bias);
    if (use_dora) {
        err = "lora: DoRA adapters (use_dora=true) in '" + cfg_path.string() + "' are not supported";
        return false;
    }
    if (lora_bias) {
        err = "lora: lora_bias=true in '" + cfg_path.string() + "' is not supported";
        return false;
    }
    if (auto it = root.obj.find("bias"); it != root.obj.end() && it->second.type == JsonVal::kStr &&
        !it->second.str.empty() && it->second.str != "none") {
        err = "lora: bias='" + it->second.str + "' in '" + cfg_path.string() + "' is not supported";
        return false;
    }
    if (auto it = root.obj.find("r"); it != root.obj.end() && it->second.type == JsonVal::kNum) {
        cfg.r = (int) std::llround(it->second.num);
    }
    if (auto it = root.obj.find("lora_alpha"); it != root.obj.end() && it->second.type == JsonVal::kNum) {
        cfg.alpha = (float) it->second.num;
        cfg.has_alpha = true;
    }
    get_bool("use_rslora", cfg.use_rslora);
    get_bool("fan_in_fan_out", cfg.fan_in_fan_out);
    if (auto it = root.obj.find("alpha_pattern"); it != root.obj.end() && it->second.type == JsonVal::kObj) {
        for (const auto& [k, v] : it->second.obj) {
            if (v.type == JsonVal::kNum) cfg.alpha_pattern[k] = (float) v.num;
        }
    }
    if (auto it = root.obj.find("rank_pattern"); it != root.obj.end() && it->second.type == JsonVal::kObj) {
        for (const auto& [k, v] : it->second.obj) {
            if (v.type == JsonVal::kNum) cfg.rank_pattern[k] = (int) std::llround(v.num);
        }
    }
    if (auto it = root.obj.find("target_parameters"); it != root.obj.end() && it->second.type == JsonVal::kArr) {
        for (const auto& v : it->second.arr) {
            if (v.type == JsonVal::kStr) cfg.target_parameters.push_back(v.str);
        }
    }
    return true;
}

float lookup_peft_alpha(const PeftConfig& cfg, const std::string& mod_key, int rank) {
    // Match exact or dot-delimited suffix against alpha_pattern (same rule as PEFT get_pattern_key).
    for (const auto& [pat, val] : cfg.alpha_pattern) {
        if (pat == mod_key) return val;
        if (mod_key.size() > pat.size() && mod_key.compare(mod_key.size() - pat.size(), pat.size(), pat) == 0 &&
            mod_key[mod_key.size() - pat.size() - 1] == '.') {
            return val;
        }
    }
    if (cfg.has_alpha) return cfg.alpha;
    return (float) rank;
}

bool strip_prefix(std::string& s, const char* pfx) {
    const size_t n = std::strlen(pfx);
    if (s.size() >= n && s.compare(0, n, pfx) == 0) {
        s.erase(0, n);
        return true;
    }
    return false;
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool map_peft_module(const std::string& sub, LoraTarget& out_tgt, bool& is_moe_experts) {
    is_moe_experts = false;
    if (sub == "linear_attn.in_proj_qkv") { out_tgt = LoraTarget::kGdnQkv; return true; }
    if (sub == "linear_attn.in_proj_z") { out_tgt = LoraTarget::kGdnZ; return true; }
    if (sub == "linear_attn.in_proj_a") { out_tgt = LoraTarget::kGdnA; return true; }
    if (sub == "linear_attn.in_proj_b") { out_tgt = LoraTarget::kGdnB; return true; }
    if (sub == "linear_attn.out_proj") { out_tgt = LoraTarget::kGdnOut; return true; }
    if (sub == "self_attn.q_proj") { out_tgt = LoraTarget::kQsaQ; return true; }
    if (sub == "self_attn.k_proj") { out_tgt = LoraTarget::kQsaK; return true; }
    if (sub == "self_attn.v_proj") { out_tgt = LoraTarget::kQsaV; return true; }
    if (sub == "self_attn.o_proj") { out_tgt = LoraTarget::kQsaO; return true; }
    if (sub == "mlp.gate") { out_tgt = LoraTarget::kMoeGate; return true; }
    if (sub == "mlp.shared_expert.gate_proj") { out_tgt = LoraTarget::kShGate; return true; }
    if (sub == "mlp.shared_expert.up_proj") { out_tgt = LoraTarget::kShUp; return true; }
    if (sub == "mlp.shared_expert.down_proj") { out_tgt = LoraTarget::kShDown; return true; }
    if (sub == "mlp.experts" || sub == "mlp.experts.down_proj") {
        is_moe_experts = true;
        return true;
    }
    return false;
}

bool load_one_peft(const std::filesystem::path& st_path, const std::filesystem::path& cfg_path, float user_scale,
                   float global_scale, const LoraModelGeom& geom, LoraHostBundle& bundle, LoraAdapterInfo& info,
                   std::string& err) {
    info.format = "peft";
    PeftConfig cfg;
    if (!load_peft_config(cfg_path, cfg, err)) return false;
    info.default_alpha = cfg.has_alpha ? cfg.alpha : (float) cfg.r;

    std::map<std::string, RawTensor> tensors;
    if (!load_safetensors(st_path.string(), tensors, err)) return false;

    // Pair up lora_A and lora_B by their canonical module base key.
    struct PairRef {
        std::string orig_mod;
        const RawTensor* a = nullptr;
        const RawTensor* b = nullptr;
    };
    std::map<std::string, PairRef> pairs;

    for (const auto& [k, t] : tensors) {
        std::string base = k;
        bool is_a = false, is_b = false;
        const char* a_sufs[] = {".lora_A.weight", ".lora_A.default.weight", ".lora_a.weight", ".lora_a"};
        const char* b_sufs[] = {".lora_B.weight", ".lora_B.default.weight", ".lora_b.weight", ".lora_b"};
        for (const char* s : a_sufs) {
            if (ends_with(base, s)) { base.resize(base.size() - std::strlen(s)); is_a = true; break; }
        }
        if (!is_a) {
            for (const char* s : b_sufs) {
                if (ends_with(base, s)) { base.resize(base.size() - std::strlen(s)); is_b = true; break; }
            }
        }
        if (!is_a && !is_b) {
            record_skipped(info, k);
            continue;
        }
        auto& pr = pairs[base];
        pr.orig_mod = base;
        if (is_a) pr.a = &t;
        else pr.b = &t;
    }

    int matched_any = 0;
    for (const auto& [mod_raw, pr] : pairs) {
        if (!pr.a || !pr.b) {
            err = "lora: unmatched LoRA A/B pair for '" + mod_raw + "' in '" + st_path.string() + "'";
            return false;
        }
        std::string mod = mod_raw;
        strip_prefix(mod, "base_model.model.");
        // Keep a clean key for pattern matching (`model.language_model.layers.L....` or `layers.L....`).
        const std::string pat_key = mod;
        // Normalize prefixes down to `layers.<L>.<submod>` or `lm_head`.
        while (strip_prefix(mod, "model.") || strip_prefix(mod, "language_model.")) {}

        // 1. Global lm_head
        if (mod == "lm_head") {
            const RawTensor& ta = *pr.a;
            const RawTensor& tb = *pr.b;
            if (ta.shape.size() != 2 || tb.shape.size() != 2) {
                err = "lora: invalid rank dimensions for lm_head in '" + st_path.string() + "'";
                return false;
            }
            std::vector<float> a_dat = ta.data;
            std::vector<float> b_dat = tb.data;
            int rank = (int) ta.shape[0];
            int in_dim = (int) ta.shape[1];
            int out_dim = (int) tb.shape[0];
            int b_rank = (int) tb.shape[1];
            // Note: in HF PEFT, `fan_in_fan_out` describes the base Conv1D weight orientation for merge;
            // `lora_A.weight` is always [r, in] and `lora_B.weight` is always [out, r].
            if (rank <= 0 || rank != b_rank || in_dim != geom.n_embd || out_dim != geom.n_vocab) {
                err = "lora: lm_head shape mismatch: A=[" + std::to_string(rank) + "," + std::to_string(in_dim) +
                      "] B=[" + std::to_string(out_dim) + "," + std::to_string(b_rank) + "] expected in=" +
                      std::to_string(geom.n_embd) + " out=" + std::to_string(geom.n_vocab);
                return false;
            }
            const float alpha = lookup_peft_alpha(cfg, pat_key, rank);
            const float denom = cfg.use_rslora ? std::sqrt((float) rank) : (float) rank;
            const float eff = user_scale * global_scale * (alpha / denom);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(a_dat) || is_all_zero(b_dat)) {
                ++info.zero_pruned;
                continue;
            }
            append_dense_stack(bundle.lm_head, a_dat, b_dat, rank, in_dim, out_dim, eff);
            info.has_lm_head = true;
            info.max_rank = std::max(info.max_rank, rank);
            continue;
        }

        // 2. Per-layer modules: `layers.<L>.<submod>`
        if (!strip_prefix(mod, "layers.")) {
            record_skipped(info, mod_raw);
            continue;
        }
        const size_t dot = mod.find('.');
        if (dot == std::string::npos || dot == 0) {
            record_skipped(info, mod_raw);
            continue;
        }
        bool digits = true;
        for (size_t i = 0; i < dot; ++i) {
            if (!std::isdigit((unsigned char) mod[i])) { digits = false; break; }
        }
        if (!digits) {
            record_skipped(info, mod_raw);
            continue;
        }
        const int64_t layer = std::stoll(mod.substr(0, dot));
        if (layer < 0 || layer >= geom.n_layers) {
            record_skipped(info, mod_raw);
            continue;
        }
        const std::string sub = mod.substr(dot + 1);
        LoraTarget tgt{};
        bool is_moe_experts = false;
        if (!map_peft_module(sub, tgt, is_moe_experts)) {
            record_skipped(info, mod_raw);
            continue;
        }

        if (is_moe_experts) {
            // PEFT ParamWrapper 3D routed-expert LoRA (OpenUncensored / nchapman Heretic):
            //   A: [E * r, n_ff] laid out as [E, r, n_ff]
            //   B: [n_embd, r * E] laid out as [n_embd, r, E] -> transpose to [E, n_embd, r]
            const RawTensor& ta = *pr.a;
            const RawTensor& tb = *pr.b;
            const int E = (int) geom.n_expert;
            const int n_ff = (int) geom.n_ff;
            const int n_embd = (int) geom.n_embd;
            if (ta.shape.size() != 2 || tb.shape.size() != 2) {
                err = "lora: unsupported 3D mlp.experts tensor rank at layer " + std::to_string(layer);
                return false;
            }
            if (ta.shape[1] != n_ff || tb.shape[0] != n_embd || ta.shape[0] != tb.shape[1] ||
                ta.shape[0] <= 0 || (ta.shape[0] % E) != 0) {
                err = "lora: mlp.experts shape mismatch at layer " + std::to_string(layer) + ": A=[" +
                      std::to_string(ta.shape[0]) + "," + std::to_string(ta.shape[1]) + "] B=[" +
                      std::to_string(tb.shape[0]) + "," + std::to_string(tb.shape[1]) +
                      "] (expected routed down_proj A=[E*r," + std::to_string(n_ff) + "] B=[" +
                      std::to_string(n_embd) + ",E*r] for E=" + std::to_string(E) + ")";
                return false;
            }
            // Validate target_parameters if present: ensure this layer targets down_proj, not gate_up_proj.
            if (!cfg.target_parameters.empty()) {
                const std::string want_suf = "layers." + std::to_string(layer) + ".mlp.experts.down_proj";
                bool ok_tp = false;
                for (const auto& tp : cfg.target_parameters) {
                    if (tp == "down_proj" || ends_with(tp, ".down_proj") || ends_with(tp, want_suf.c_str())) {
                        ok_tp = true;
                        break;
                    }
                }
                if (!ok_tp) {
                    err = "lora: mlp.experts target_parameters at layer " + std::to_string(layer) +
                          " does not target down_proj (only routed-expert down_proj LoRA is supported)";
                    return false;
                }
            }
            const int rank = (int) (ta.shape[0] / E);
            const float alpha = lookup_peft_alpha(cfg, pat_key, rank);
            const float denom = cfg.use_rslora ? std::sqrt((float) rank) : (float) rank;
            const float eff = user_scale * global_scale * (alpha / denom);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
                ++info.zero_pruned;
                continue;
            }
            // Transpose B from [n_embd, rank, E] to [E, n_embd, rank].
            std::vector<float> b_e((size_t) E * (size_t) n_embd * (size_t) rank);
            for (int o = 0; o < n_embd; ++o) {
                for (int ri = 0; ri < rank; ++ri) {
                    const float* src_row = tb.data.data() + ((size_t) o * (size_t) rank + (size_t) ri) * (size_t) E;
                    for (int e = 0; e < E; ++e) {
                        b_e[((size_t) e * (size_t) n_embd + (size_t) o) * (size_t) rank + (size_t) ri] = src_row[e];
                    }
                }
            }
            append_moe_down_stack(bundle.moe_down[(size_t) layer], ta.data, b_e, rank, E, n_ff, n_embd, eff);
            ++info.moe_down_layers;
            info.max_rank = std::max(info.max_rank, rank);
            continue;
        }

        // Dense per-layer target
        const bool qsa = is_qsa_layer_geom(geom, layer);
        const bool tgt_is_gdn = (tgt == LoraTarget::kGdnQkv || tgt == LoraTarget::kGdnZ ||
                                 tgt == LoraTarget::kGdnA || tgt == LoraTarget::kGdnB ||
                                 tgt == LoraTarget::kGdnOut);
        const bool tgt_is_qsa = (tgt == LoraTarget::kQsaQ || tgt == LoraTarget::kQsaK ||
                                 tgt == LoraTarget::kQsaV || tgt == LoraTarget::kQsaO);
        if ((tgt_is_gdn && qsa) || (tgt_is_qsa && !qsa)) {
            err = "lora: layer " + std::to_string(layer) + " is a " + (qsa ? "QSA" : "GDN") +
                  " layer, incompatible with target '" + sub + "'";
            return false;
        }

        const RawTensor& ta = *pr.a;
        const RawTensor& tb = *pr.b;
        if (ta.shape.size() != 2 || tb.shape.size() != 2) {
            err = "lora: expected 2D A/B tensors for '" + mod_raw + "'";
            return false;
        }
        std::vector<float> a_dat = ta.data;
        std::vector<float> b_dat = tb.data;
        int rank = (int) ta.shape[0];
        int in_dim = (int) ta.shape[1];
        int out_dim = (int) tb.shape[0];
        int b_rank = (int) tb.shape[1];
        int want_in = 0, want_out = 0;
        expected_dense_dims(tgt, geom, want_in, want_out);
        if (rank <= 0 || rank != b_rank || in_dim != want_in || out_dim != want_out) {
            err = "lora: shape mismatch for '" + mod_raw + "': A=[" + std::to_string(rank) + "," +
                  std::to_string(in_dim) + "] B=[" + std::to_string(out_dim) + "," + std::to_string(b_rank) +
                  "] expected in=" + std::to_string(want_in) + " out=" + std::to_string(want_out);
            return false;
        }
        const float alpha = lookup_peft_alpha(cfg, pat_key, rank);
        const float denom = cfg.use_rslora ? std::sqrt((float) rank) : (float) rank;
        const float eff = user_scale * global_scale * (alpha / denom);
        ++matched_any;
        if (eff == 0.0f || is_all_zero(a_dat) || is_all_zero(b_dat)) {
            ++info.zero_pruned;
            continue;
        }
        apply_gdn_vhead_perm_if_needed(tgt, a_dat, b_dat, rank, in_dim, out_dim, geom, /*is_peft=*/true);
        append_dense_stack(bundle.dense_at(layer, tgt), a_dat, b_dat, rank, in_dim, out_dim, eff);
        ++info.dense_hooks;
        info.max_rank = std::max(info.max_rank, rank);
    }

    if (matched_any == 0) {
        err = "lora: no compatible LoRA tensors found in PEFT file '" + st_path.string() + "'";
        return false;
    }
    return true;
}

// ================================ GGUF Adapter Loader ================================

bool split_fused_gguf_2way(const std::vector<float>& a_full, const std::vector<float>& b_full, int r_full, int in_dim,
                           int out0, int out1, std::vector<float>& a0, std::vector<float>& b0, int& r0,
                           std::vector<float>& a1, std::vector<float>& b1, int& r1) {
    // Check if r_full is even and b_full is block-diagonal:
    //   rows [0..out0) have zeros in cols [r_half..r_full)
    //   rows [out0..out0+out1) have zeros in cols [0..r_half)
    bool block_diag = (r_full >= 2 && (r_full % 2) == 0);
    const int rh = r_full / 2;
    if (block_diag) {
        for (int o = 0; o < out0 && block_diag; ++o) {
            const float* row = b_full.data() + (size_t) o * (size_t) r_full;
            for (int c = rh; c < r_full; ++c) {
                if (row[c] != 0.0f) { block_diag = false; break; }
            }
        }
        for (int o = out0; o < out0 + out1 && block_diag; ++o) {
            const float* row = b_full.data() + (size_t) o * (size_t) r_full;
            for (int c = 0; c < rh; ++c) {
                if (row[c] != 0.0f) { block_diag = false; break; }
            }
        }
    }
    if (block_diag) {
        r0 = rh;
        r1 = rh;
        a0.assign(a_full.begin(), a_full.begin() + (ptrdiff_t) rh * in_dim);
        a1.assign(a_full.begin() + (ptrdiff_t) rh * in_dim, a_full.end());
        b0.resize((size_t) out0 * (size_t) rh);
        for (int o = 0; o < out0; ++o) {
            std::memcpy(b0.data() + (size_t) o * (size_t) rh, b_full.data() + (size_t) o * (size_t) r_full,
                        (size_t) rh * sizeof(float));
        }
        b1.resize((size_t) out1 * (size_t) rh);
        for (int o = 0; o < out1; ++o) {
            std::memcpy(b1.data() + (size_t) o * (size_t) rh,
                        b_full.data() + (size_t) (out0 + o) * (size_t) r_full + (size_t) rh,
                        (size_t) rh * sizeof(float));
        }
        return true;
    }
    // General (dense) fused tensor: both halves keep full rank r_full and share A.
    r0 = r_full;
    r1 = r_full;
    a0 = a_full;
    a1 = a_full;
    b0.assign(b_full.begin(), b_full.begin() + (ptrdiff_t) out0 * r_full);
    b1.assign(b_full.begin() + (ptrdiff_t) out0 * r_full, b_full.end());
    return false;
}

bool load_one_gguf(const std::filesystem::path& path, float user_scale, float global_scale, const LoraModelGeom& geom,
                   LoraHostBundle& bundle, LoraAdapterInfo& info, std::string& err) {
    info.format = "gguf";
    std::map<std::string, RawTensor> tensors;
    float gguf_alpha = 0.0f;
    bool has_alpha = false;
    if (!load_gguf_lora(path.string(), tensors, gguf_alpha, has_alpha, err)) return false;
    info.default_alpha = gguf_alpha;

    struct PairRef {
        const RawTensor* a = nullptr;
        const RawTensor* b = nullptr;
    };
    std::map<std::string, PairRef> pairs;
    for (const auto& [k, t] : tensors) {
        if (ends_with(k, ".lora_a")) {
            pairs[k.substr(0, k.size() - 7)].a = &t;
        } else if (ends_with(k, ".lora_b")) {
            pairs[k.substr(0, k.size() - 7)].b = &t;
        } else {
            record_skipped(info, k);
        }
    }

    int matched_any = 0;
    for (const auto& [base_raw, pr] : pairs) {
        if (!pr.a || !pr.b) {
            err = "lora: unmatched GGUF lora_a/lora_b pair for '" + base_raw + "' in '" + path.string() + "'";
            return false;
        }
        std::string base = base_raw;
        if (ends_with(base, ".weight")) base.resize(base.size() - 7);

        // 1. Global lm_head (`output.weight`)
        if (base == "output") {
            const RawTensor& ta = *pr.a;
            const RawTensor& tb = *pr.b;
            if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1] ||
                ta.shape[1] != geom.n_embd || tb.shape[0] != geom.n_vocab) {
                err = "lora: GGUF output.weight shape mismatch in '" + path.string() + "'";
                return false;
            }
            const int rank = (int) ta.shape[0];
            const float alpha = has_alpha ? gguf_alpha : (float) rank;
            const float eff = user_scale * global_scale * (alpha / (float) rank);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
                ++info.zero_pruned;
                continue;
            }
            append_dense_stack(bundle.lm_head, ta.data, tb.data, rank, (int) ta.shape[1], (int) tb.shape[0], eff);
            info.has_lm_head = true;
            info.max_rank = std::max(info.max_rank, rank);
            continue;
        }

        // 2. Per-layer tensors: `blk.<L>.<name>`
        if (!strip_prefix(base, "blk.")) {
            record_skipped(info, base_raw);
            continue;
        }
        const size_t dot = base.find('.');
        if (dot == std::string::npos || dot == 0) {
            record_skipped(info, base_raw);
            continue;
        }
        bool digits = true;
        for (size_t i = 0; i < dot; ++i) {
            if (!std::isdigit((unsigned char) base[i])) { digits = false; break; }
        }
        if (!digits) {
            record_skipped(info, base_raw);
            continue;
        }
        const int64_t layer = std::stoll(base.substr(0, dot));
        if (layer < 0 || layer >= geom.n_layers) {
            record_skipped(info, base_raw);
            continue;
        }
        const std::string sub = base.substr(dot + 1);
        const RawTensor& ta = *pr.a;
        const RawTensor& tb = *pr.b;

        // 2a. 3D routed-expert down_proj: `blk.L.ffn_down_exps`
        if (sub == "ffn_down_exps") {
            if (ta.shape.size() != 3 || tb.shape.size() != 3 ||
                ta.shape[0] != geom.n_expert || tb.shape[0] != geom.n_expert ||
                ta.shape[1] != tb.shape[2] || ta.shape[2] != geom.n_ff || tb.shape[1] != geom.n_embd) {
                err = "lora: GGUF ffn_down_exps shape mismatch at layer " + std::to_string(layer);
                return false;
            }
            const int rank = (int) ta.shape[1];
            const float alpha = has_alpha ? gguf_alpha : (float) rank;
            const float eff = user_scale * global_scale * (alpha / (float) rank);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
                ++info.zero_pruned;
                continue;
            }
            append_moe_down_stack(bundle.moe_down[(size_t) layer], ta.data, tb.data, rank, (int) geom.n_expert,
                                  (int) geom.n_ff, (int) geom.n_embd, eff);
            ++info.moe_down_layers;
            info.max_rank = std::max(info.max_rank, rank);
            continue;
        }

        // 2b. Fused GDN `attn_qkv_gate` -> kGdnQkv (top C) + kGdnZ (bottom ZV)
        if (sub == "attn_qkv_gate") {
            const int C = (int) geom.ssm_conv_channels;
            const int ZV = (int) geom.ssm_value_dim;
            if (is_qsa_layer_geom(geom, layer)) {
                err = "lora: GGUF attn_qkv_gate at QSA layer " + std::to_string(layer);
                return false;
            }
            if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1] ||
                ta.shape[1] != geom.n_embd || tb.shape[0] != C + ZV) {
                err = "lora: GGUF attn_qkv_gate shape mismatch at layer " + std::to_string(layer);
                return false;
            }
            const int r_full = (int) ta.shape[0];
            const float alpha = has_alpha ? gguf_alpha : (float) r_full;
            // llama.cpp scales the fused tensor by alpha / r_full (convert_lora_to_gguf pre-multiplied B by 2).
            const float eff = user_scale * global_scale * (alpha / (float) r_full);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
                ++info.zero_pruned;
                continue;
            }
            std::vector<float> a0, b0, a1, b1;
            int r0 = 0, r1 = 0;
            split_fused_gguf_2way(ta.data, tb.data, r_full, (int) geom.n_embd, C, ZV, a0, b0, r0, a1, b1, r1);
            if (!is_all_zero(a0) && !is_all_zero(b0)) {
                apply_gdn_vhead_perm_if_needed(LoraTarget::kGdnQkv, a0, b0, r0, (int) geom.n_embd, C, geom, false);
                append_dense_stack(bundle.dense_at(layer, LoraTarget::kGdnQkv), a0, b0, r0, (int) geom.n_embd, C, eff);
                ++info.dense_hooks;
                info.max_rank = std::max(info.max_rank, r0);
            } else {
                ++info.zero_pruned;
            }
            if (!is_all_zero(a1) && !is_all_zero(b1)) {
                apply_gdn_vhead_perm_if_needed(LoraTarget::kGdnZ, a1, b1, r1, (int) geom.n_embd, ZV, geom, false);
                append_dense_stack(bundle.dense_at(layer, LoraTarget::kGdnZ), a1, b1, r1, (int) geom.n_embd, ZV, eff);
                ++info.dense_hooks;
                info.max_rank = std::max(info.max_rank, r1);
            } else {
                ++info.zero_pruned;
            }
            continue;
        }

        // 2c. Fused GDN `ssm_beta_alpha` -> kGdnB (top HV) + kGdnA (bottom HV)
        if (sub == "ssm_beta_alpha") {
            const int HV = (int) geom.ssm_v_heads;
            if (is_qsa_layer_geom(geom, layer)) {
                err = "lora: GGUF ssm_beta_alpha at QSA layer " + std::to_string(layer);
                return false;
            }
            if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1] ||
                ta.shape[1] != geom.n_embd || tb.shape[0] != 2 * HV) {
                err = "lora: GGUF ssm_beta_alpha shape mismatch at layer " + std::to_string(layer);
                return false;
            }
            const int r_full = (int) ta.shape[0];
            const float alpha = has_alpha ? gguf_alpha : (float) r_full;
            const float eff = user_scale * global_scale * (alpha / (float) r_full);
            ++matched_any;
            if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
                ++info.zero_pruned;
                continue;
            }
            std::vector<float> a_b, b_b, a_a, b_a;
            int rb = 0, ra = 0;
            split_fused_gguf_2way(ta.data, tb.data, r_full, (int) geom.n_embd, HV, HV, a_b, b_b, rb, a_a, b_a, ra);
            if (!is_all_zero(a_b) && !is_all_zero(b_b)) {
                apply_gdn_vhead_perm_if_needed(LoraTarget::kGdnB, a_b, b_b, rb, (int) geom.n_embd, HV, geom, false);
                append_dense_stack(bundle.dense_at(layer, LoraTarget::kGdnB), a_b, b_b, rb, (int) geom.n_embd, HV, eff);
                ++info.dense_hooks;
                info.max_rank = std::max(info.max_rank, rb);
            } else {
                ++info.zero_pruned;
            }
            if (!is_all_zero(a_a) && !is_all_zero(b_a)) {
                apply_gdn_vhead_perm_if_needed(LoraTarget::kGdnA, a_a, b_a, ra, (int) geom.n_embd, HV, geom, false);
                append_dense_stack(bundle.dense_at(layer, LoraTarget::kGdnA), a_a, b_a, ra, (int) geom.n_embd, HV, eff);
                ++info.dense_hooks;
                info.max_rank = std::max(info.max_rank, ra);
            } else {
                ++info.zero_pruned;
            }
            continue;
        }

        // 2d. Standard unfused GGUF dense targets
        LoraTarget tgt{};
        bool mapped = true;
        if (sub == "attn_qkv") tgt = LoraTarget::kGdnQkv;
        else if (sub == "attn_gate") tgt = LoraTarget::kGdnZ;
        else if (sub == "ssm_alpha") tgt = LoraTarget::kGdnA;
        else if (sub == "ssm_beta") tgt = LoraTarget::kGdnB;
        else if (sub == "ssm_out") tgt = LoraTarget::kGdnOut;
        else if (sub == "attn_q") tgt = LoraTarget::kQsaQ;
        else if (sub == "attn_k") tgt = LoraTarget::kQsaK;
        else if (sub == "attn_v") tgt = LoraTarget::kQsaV;
        else if (sub == "attn_output") tgt = LoraTarget::kQsaO;
        else if (sub == "ffn_gate_inp") tgt = LoraTarget::kMoeGate;
        else if (sub == "ffn_gate_shexp") tgt = LoraTarget::kShGate;
        else if (sub == "ffn_up_shexp") tgt = LoraTarget::kShUp;
        else if (sub == "ffn_down_shexp") tgt = LoraTarget::kShDown;
        else mapped = false;

        if (!mapped) {
            record_skipped(info, base_raw);
            continue;
        }

        const bool qsa = is_qsa_layer_geom(geom, layer);
        const bool tgt_is_gdn = (tgt == LoraTarget::kGdnQkv || tgt == LoraTarget::kGdnZ ||
                                 tgt == LoraTarget::kGdnA || tgt == LoraTarget::kGdnB ||
                                 tgt == LoraTarget::kGdnOut);
        const bool tgt_is_qsa = (tgt == LoraTarget::kQsaQ || tgt == LoraTarget::kQsaK ||
                                 tgt == LoraTarget::kQsaV || tgt == LoraTarget::kQsaO);
        if ((tgt_is_gdn && qsa) || (tgt_is_qsa && !qsa)) {
            err = "lora: GGUF target '" + base_raw + "' is incompatible with layer " + std::to_string(layer);
            return false;
        }

        int want_in = 0, want_out = 0;
        expected_dense_dims(tgt, geom, want_in, want_out);
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1] ||
            ta.shape[1] != want_in || tb.shape[0] != want_out) {
            err = "lora: GGUF shape mismatch for '" + base_raw + "': A=[" + std::to_string(ta.shape[0]) + "," +
                  std::to_string(ta.shape[1]) + "] B=[" + std::to_string(tb.shape[0]) + "," +
                  std::to_string(tb.shape[1]) + "] expected in=" + std::to_string(want_in) + " out=" +
                  std::to_string(want_out);
            return false;
        }
        const int rank = (int) ta.shape[0];
        const float alpha = has_alpha ? gguf_alpha : (float) rank;
        const float eff = user_scale * global_scale * (alpha / (float) rank);
        ++matched_any;
        if (eff == 0.0f || is_all_zero(ta.data) || is_all_zero(tb.data)) {
            ++info.zero_pruned;
            continue;
        }
        std::vector<float> a_dat = ta.data;
        std::vector<float> b_dat = tb.data;
        apply_gdn_vhead_perm_if_needed(tgt, a_dat, b_dat, rank, want_in, want_out, geom, /*is_peft=*/false);
        append_dense_stack(bundle.dense_at(layer, tgt), a_dat, b_dat, rank, want_in, want_out, eff);
        ++info.dense_hooks;
        info.max_rank = std::max(info.max_rank, rank);
    }

    if (matched_any == 0) {
        err = "lora: no compatible LoRA tensors found in GGUF file '" + path.string() + "'";
        return false;
    }
    return true;
}

uint64_t compute_bundle_fingerprint(const LoraHostBundle& b) {
    if (b.empty()) return 0;
    uint64_t h = 1469598103934665603ull;
    auto mix_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xffu;
            h *= 1099511628211ull;
        }
    };
    auto mix_bytes = [&](const void* ptr, size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    auto mix_floats_sampled = [&](const std::vector<float>& v) {
        mix_u64((uint64_t) v.size());
        if (v.empty()) return;
        const size_t step = std::max<size_t>(1, v.size() / 64);
        for (size_t i = 0; i < v.size(); i += step) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v[i], 4);
            mix_u64(bits);
        }
        uint32_t last_bits = 0;
        std::memcpy(&last_bits, &v.back(), 4);
        mix_u64(last_bits);
    };
    mix_bytes("STRATA_LORA_V1", 14);
    for (size_t i = 0; i < b.dense.size(); ++i) {
        const auto& d = b.dense[i];
        if (!d.valid()) continue;
        mix_u64(i);
        mix_u64((uint64_t) d.rank);
        mix_floats_sampled(d.a);
        mix_floats_sampled(d.b_eff);
    }
    for (size_t l = 0; l < b.moe_down.size(); ++l) {
        const auto& m = b.moe_down[l];
        if (!m.valid()) continue;
        mix_u64(0x100000ull + l);
        mix_u64((uint64_t) m.rank);
        mix_floats_sampled(m.a);
        mix_floats_sampled(m.b_eff);
    }
    if (b.lm_head.valid()) {
        mix_u64(0x200000ull);
        mix_u64((uint64_t) b.lm_head.rank);
        mix_floats_sampled(b.lm_head.a);
        mix_floats_sampled(b.lm_head.b_eff);
    }
    return h == 0 ? 1 : h;
}

}  // namespace

bool lora_load_stack(const std::vector<LoraSpec>& specs, float global_scale, const LoraModelGeom& geom,
                     LoraHostBundle& out, std::string& summary, std::string& err) {
    out = LoraHostBundle{};
    out.geom = geom;
    out.global_scale = global_scale;
    if (specs.empty()) {
        summary = "none";
        return true;
    }
    if (!std::isfinite(global_scale)) {
        err = "lora: --lora-scale must be finite";
        return false;
    }
    if (geom.n_layers <= 0 || geom.n_embd <= 0) {
        err = "lora: invalid model geometry";
        return false;
    }

    out.dense.resize((size_t) geom.n_layers * (size_t) LoraTarget::kCount);
    out.moe_down.resize((size_t) geom.n_layers);

    for (const auto& sp : specs) {
        if (!std::isfinite(sp.scale)) {
            err = "lora: non-finite scale for '" + sp.path + "'";
            return false;
        }
        std::filesystem::path p(sp.path);
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) {
            err = "lora: path does not exist: '" + sp.path + "'";
            return false;
        }

        LoraAdapterInfo info;
        info.path = sp.path;
        info.user_scale = sp.scale;

        if (std::filesystem::is_directory(p, ec)) {
            const std::filesystem::path st_path = p / "adapter_model.safetensors";
            const std::filesystem::path cfg_path = p / "adapter_config.json";
            if (!std::filesystem::exists(st_path, ec)) {
                err = "lora: directory '" + sp.path + "' does not contain adapter_model.safetensors";
                return false;
            }
            if (!load_one_peft(st_path, cfg_path, sp.scale, global_scale, geom, out, info, err)) return false;
        } else {
            std::string ext = p.extension().string();
            for (char& c : ext) c = (char) std::tolower((unsigned char) c);
            if (ext == ".gguf") {
                if (!load_one_gguf(p, sp.scale, global_scale, geom, out, info, err)) return false;
            } else if (ext == ".safetensors") {
                const std::filesystem::path cfg_path = p.parent_path() / "adapter_config.json";
                if (!load_one_peft(p, cfg_path, sp.scale, global_scale, geom, out, info, err)) return false;
            } else {
                // Probe magic bytes: GGUF starts with "GGUF"
                std::ifstream probe(p, std::ios::binary);
                char magic[4] = {};
                probe.read(magic, 4);
                if (probe && std::memcmp(magic, "GGUF", 4) == 0) {
                    if (!load_one_gguf(p, sp.scale, global_scale, geom, out, info, err)) return false;
                } else {
                    const std::filesystem::path cfg_path = p.parent_path() / "adapter_config.json";
                    if (!load_one_peft(p, cfg_path, sp.scale, global_scale, geom, out, info, err)) return false;
                }
            }
        }
        out.adapters.push_back(std::move(info));
    }

    // Aggregate stacked statistics.
    out.max_in_dim = (int) geom.n_embd;
    for (const auto& d : out.dense) {
        if (!d.valid()) continue;
        ++out.total_dense_hooks;
        out.max_dense_rank = std::max(out.max_dense_rank, d.rank);
        out.max_in_dim = std::max(out.max_in_dim, d.in_dim);
    }
    for (const auto& m : out.moe_down) {
        if (!m.valid()) continue;
        ++out.total_moe_down_layers;
        out.max_moe_down_rank = std::max(out.max_moe_down_rank, m.rank);
    }
    if (out.lm_head.valid()) {
        out.max_dense_rank = std::max(out.max_dense_rank, out.lm_head.rank);
        out.max_in_dim = std::max(out.max_in_dim, out.lm_head.in_dim);
    }
    out.fingerprint = compute_bundle_fingerprint(out);

    char buf[256];
    std::snprintf(buf, sizeof buf, "adapters=%zu dense_hooks=%d (max_r=%d) moe_down_layers=%d (max_r=%d) lm_head=%d",
                  out.adapters.size(), out.total_dense_hooks, out.max_dense_rank, out.total_moe_down_layers,
                  out.max_moe_down_rank, out.lm_head.valid() ? out.lm_head.rank : 0);
    summary = buf;
    return true;
}

}  // namespace strata::core
