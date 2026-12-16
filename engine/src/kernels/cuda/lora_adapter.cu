// src/kernels/cuda/lora_adapter.cu - Optimized stackable PEFT / GGUF LoRA runtime & CUDA/HIP kernels.
#include "strata/kernels/lora_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kMaxDevices = 16;
constexpr int kDecodeMaxTok = 64;     // per-stream lock-free decode scratch cap (covers kVerifyMaxT up to 64)
constexpr int kDecodeMaxOut = 16384;  // larger outputs (e.g. lm_head) use the prefill path on cs
constexpr size_t kMaxPfTmpBytes = 4ull * 1024ull * 1024ull;

struct LoraQ81Block {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t qs[32];
};
static_assert(sizeof(LoraQ81Block) == 36);

struct LoraDeviceStore {
    bool ready = false;
    int device = -1;
    int warp_size = 32;
    std::vector<void*> dev_allocs;
    size_t alloc_bytes = 0;

    // Dense per-layer pairs: [layer * kCount + target]
    std::vector<LoraDenseDev> dense;
    // Per-layer 3D routed-expert down_proj: [layer]
    std::vector<LoraMoeDownDev> moe_down;
    // Global lm_head
    LoraDenseDev lm_head;

    // Fixed scratch buffers (zero token-path allocs, CUDA/HIP-graph safe):
    //   d_dec_tmp[0]: cs targets (kGdnQkv, kGdnOut, kQsaK/V, kQsaO, kMoeGate)
    //   d_dec_tmp[1]: sh_cs_ targets (kShGate, kShUp, kShDown)
    //   d_dec_tmp[2]: side2_ targets (kGdnZ, kQsaQ)
    //   (kGdnA/B on side_ use zero-scratch fused lora_gdn_ab_add_epilogue_kernel)
    //   d_pf_tmp:     prefill (n_tok > 64) & lm_head (strictly single-stream on cs)
    float* d_dec_tmp[3] = {nullptr, nullptr, nullptr};  // each [2 * kDecodeMaxTok * max_rank]
    float* d_pf_tmp = nullptr;                          // [pf_chunk_tok * max_rank]
    int max_rank = 0;
    int pf_chunk_tok = 0;

    void* alloc_dev(size_t bytes, std::string& err) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("lora_adapter: cudaMalloc failed (") + std::to_string((bytes + (1ull << 20) - 1) >> 20) +
                  " MiB): " + cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        alloc_bytes += bytes;
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("lora_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    // Transpose host [out_dim, rank] -> [rank, out_dim] for 100% coalesced 128-bit GPU reads.
    float* upload_f32_transposed(const std::vector<float>& src, int out_dim, int rank, std::string& err) {
        std::vector<float> t((size_t) rank * (size_t) out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float* row = src.data() + (size_t) o * (size_t) rank;
            for (int r = 0; r < rank; ++r) {
                t[(size_t) r * (size_t) out_dim + (size_t) o] = row[r];
            }
        }
        return upload_f32(t, err);
    }

    uint16_t* upload_f16_from_f32(const std::vector<float>& v, std::string& err) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = f16_from_f32(v[i]);
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(h.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("lora_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    // Transpose host [n_expert, n_embd, rank] -> [n_expert, rank, n_embd] in IEEE FP16.
    uint16_t* upload_moe_b_f16_transposed(const std::vector<float>& src, int n_expert, int n_embd, int rank,
                                          std::string& err) {
        std::vector<uint16_t> h((size_t) n_expert * (size_t) rank * (size_t) n_embd);
        for (int e = 0; e < n_expert; ++e) {
            const float* se = src.data() + (size_t) e * (size_t) n_embd * (size_t) rank;
            uint16_t* de = h.data() + (size_t) e * (size_t) rank * (size_t) n_embd;
            for (int o = 0; o < n_embd; ++o) {
                const float* row = se + (size_t) o * (size_t) rank;
                for (int r = 0; r < rank; ++r) {
                    de[(size_t) r * (size_t) n_embd + (size_t) o] = f16_from_f32(row[r]);
                }
            }
        }
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(h.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("lora_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            (void) cudaGetDevice(&prev);
            (void) cudaSetDevice(device);
            for (void* p : dev_allocs) (void) cudaFree(p);
            if (prev >= 0 && prev != device) (void) cudaSetDevice(prev);
        } else {
            for (void* p : dev_allocs) (void) cudaFree(p);
        }
        dev_allocs.clear();
        alloc_bytes = 0;
        dense.clear();
        moe_down.clear();
        lm_head = LoraDenseDev{};
        d_dec_tmp[0] = d_dec_tmp[1] = d_dec_tmp[2] = nullptr;
        d_pf_tmp = nullptr;
        max_rank = 0;
        pf_chunk_tok = 0;
        warp_size = 32;
        ready = false;
        device = -1;
    }
};

// Host copy of 3D routed-expert down_proj weights in FP16 for CPU-offloaded experts (partial residency).
struct LoraMoeDownHostF16 {
    int n_expert = 0;
    int n_ff = 0;
    int n_embd = 0;
    int rank = 0;
    std::vector<uint16_t> a_f16;        // [n_expert, rank, n_ff]
    std::vector<uint16_t> b_eff_f16_t;  // [n_expert, rank, n_embd]
    bool valid() const { return rank > 0 && !a_f16.empty() && !b_eff_f16_t.empty(); }
};

LoraAdapter g_pub;
LoraDeviceStore g_stores[kMaxDevices];
std::vector<LoraSpec> g_specs;
float g_global_scale = 1.0f;
LoraModelGeom g_geom{};
std::vector<LoraMoeDownHostF16> g_host_moe_down;

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoraDeviceStore& current_store() { return g_stores[current_dev()]; }

int dec_tmp_slot_of(LoraTarget target) {
    switch (target) {
        case LoraTarget::kShGate:
        case LoraTarget::kShUp:
        case LoraTarget::kShDown:
            return 1;
        case LoraTarget::kGdnZ:
        case LoraTarget::kQsaQ:
            return 2;
        default:
            return 0;
    }
}

template <int Fmt>
bool is_vec_in(const void* x, int in_dim, int x_ld) {
    if ((in_dim & 3) != 0 || (x_ld & 3) != 0) return false;
    const uintptr_t mask = (Fmt == 0) ? 15u : 7u;
    return (reinterpret_cast<uintptr_t>(x) & mask) == 0;
}

bool is_vec_out(const float* y, int out_dim, int y_ld) {
    return ((out_dim & 3) == 0) && ((y_ld & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
}

// ================================ DEVICE HELPERS ================================

__device__ __forceinline__ float dev_f32_from_f16(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t dev_f16_sat(float f) {
    return __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}

template <int Fmt>
__device__ __forceinline__ const void* dev_row_ptr(const void* x, int row, int ld) {
    if constexpr (Fmt == 0) {
        return static_cast<const float*>(x) + (size_t) row * (size_t) ld;
    } else {
        return static_cast<const uint16_t*>(x) + (size_t) row * (size_t) ld;
    }
}

template <int Fmt>
__device__ __forceinline__ float dev_load_f32(const void* row, int k) {
    if constexpr (Fmt == 0) {
        return static_cast<const float*>(row)[k];
    } else if constexpr (Fmt == 1) {
        return dev_f32_from_f16(static_cast<const uint16_t*>(row)[k]);
    } else {
        return f32_from_bf16(static_cast<const uint16_t*>(row)[k]);
    }
}

template <int Fmt>
__device__ __forceinline__ float4 dev_load_f32x4(const void* row, int k4) {
    if constexpr (Fmt == 0) {
        return reinterpret_cast<const float4*>(row)[k4];
    } else if constexpr (Fmt == 1) {
        const uint2 u = reinterpret_cast<const uint2*>(row)[k4];
        return make_float4(dev_f32_from_f16((uint16_t) (u.x & 0xFFFFu)), dev_f32_from_f16((uint16_t) (u.x >> 16)),
                           dev_f32_from_f16((uint16_t) (u.y & 0xFFFFu)), dev_f32_from_f16((uint16_t) (u.y >> 16)));
    } else {
        const uint2 u = reinterpret_cast<const uint2*>(row)[k4];
        return make_float4(f32_from_bf16((uint16_t) (u.x & 0xFFFFu)), f32_from_bf16((uint16_t) (u.x >> 16)),
                           f32_from_bf16((uint16_t) (u.y & 0xFFFFu)), f32_from_bf16((uint16_t) (u.y >> 16)));
    }
}

__device__ __forceinline__ float warp_sum_f(float v) {
#if defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_down(v, off);
    return __shfl(v, 0);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#endif
}

// Barrier-tight 4-way block reduction for 256 threads (Wave32 or Wave64).
__device__ __forceinline__ void block_sum4_256(float& v0, float& v1, float& v2, float& v3, float* s_red, float* s_out) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int warp = tid / warpSize;
    const int nwarps = 256 / warpSize;
    v0 = warp_sum_f(v0);
    v1 = warp_sum_f(v1);
    v2 = warp_sum_f(v2);
    v3 = warp_sum_f(v3);
    if (lane == 0) {
        s_red[warp] = v0;
        s_red[8 + warp] = v1;
        s_red[16 + warp] = v2;
        s_red[24 + warp] = v3;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        const int base = tid * 8;
        for (int w = 0; w < nwarps; ++w) tot += s_red[base + w];
        s_out[tid] = tot;
    }
    __syncthreads();
    v0 = s_out[0];
    v1 = s_out[1];
    v2 = s_out[2];
    v3 = s_out[3];
}

// ================================ HIGH-CU DECODE 2-STAGE DENSE KERNELS ================================

// Stage A (small rank < 16): 1 block per (rank, token) for full CU occupancy; ONLY 1 __syncthreads()!
template <int Fmt>
__global__ void lora_dec_a_1tok_kernel(const void* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank, bool vec_in) {
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int bdim = (int) blockDim.x;
    const int lane = tid & (warpSize - 1);
    const int warp = tid / warpSize;
    const int nwarps = bdim / warpSize;

    const void* x_row = dev_row_ptr<Fmt>(x, t, x_ld);
    float sum = 0.0f;
    if (vec_in) {
        const int in_dim4 = in_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a + (size_t) r * (size_t) in_dim);
        for (int k4 = tid; k4 < in_dim4; k4 += bdim) {
            const float4 av = a4[k4];
            const float4 xv = dev_load_f32x4<Fmt>(x_row, k4);
            sum = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, sum))));
        }
    } else {
        const float* ar = a + (size_t) r * (size_t) in_dim;
        for (int k = tid; k < in_dim; k += bdim) sum = fmaf(ar[k], dev_load_f32<Fmt>(x_row, k), sum);
    }

    __shared__ float s_red[8];
    const float ws = warp_sum_f(sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_red[w];
        tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Stage A (large rank >= 16, e.g. r=50): 1 block per (rank, 8-tok tile) -> reuses A[r] up to 8x in registers across
// all rank CUs with ONLY 1 __syncthreads()!
template <int Fmt, int MaxT>
__global__ void lora_dec_a_multi_kernel(const void* __restrict__ x, int x_ld, const float* __restrict__ a,
                                        float* __restrict__ tmp, int in_dim, int rank, int n_tok, bool vec_in) {
    const int r = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * MaxT;
    const int nt = min(MaxT, n_tok - t0);
    if (nt <= 0) return;

    const int tid = (int) threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int warp = tid / warpSize;
    const int nwarps = 256 / warpSize;

    const void* x_rows[MaxT];
    float sum[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        x_rows[t] = (t < nt) ? dev_row_ptr<Fmt>(x, t0 + t, x_ld) : nullptr;
        sum[t] = 0.0f;
    }

    if (vec_in) {
        const int in_dim4 = in_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a + (size_t) r * (size_t) in_dim);
        for (int k4 = tid; k4 < in_dim4; k4 += 256) {
            const float4 av = a4[k4];
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (t < nt) {
                    const float4 xv = dev_load_f32x4<Fmt>(x_rows[t], k4);
                    sum[t] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, sum[t]))));
                }
            }
        }
    } else {
        const float* ar = a + (size_t) r * (size_t) in_dim;
        for (int k = tid; k < in_dim; k += 256) {
            const float av = ar[k];
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (t < nt) sum[t] = fmaf(av, dev_load_f32<Fmt>(x_rows[t], k), sum[t]);
            }
        }
    }

    __shared__ float s_red[MaxT * 8];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < nt) {
            const float ws = warp_sum_f(sum[t]);
            if (lane == 0) s_red[t * 8 + warp] = ws;
        }
    }
    __syncthreads();
    if (tid < nt) {
        float tot = 0.0f;
        const int base = tid * 8;
        for (int w = 0; w < nwarps; ++w) tot += s_red[base + w];
        tmp[(size_t) (t0 + tid) * (size_t) rank + (size_t) r] = tot;
    }
}

// Paired Stage A (shared-expert gate+up, QSA k+v): single launch across grid(r0 + r1, n_tok).
__global__ void lora_dec_a_pair_kernel(const float* __restrict__ x, int x_ld, int in_dim,
                                       const float* __restrict__ a0, float* __restrict__ tmp0, int r0,
                                       const float* __restrict__ a1, float* __restrict__ tmp1, int r1, bool vec_in) {
    const int bx = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const bool is1 = (bx >= r0);
    const int r = is1 ? (bx - r0) : bx;
    const int rank = is1 ? r1 : r0;
    const float* a = is1 ? a1 : a0;
    float* tmp = is1 ? tmp1 : tmp0;

    const int tid = (int) threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int warp = tid / warpSize;
    const int nwarps = 256 / warpSize;

    const float* xr = x + (size_t) t * (size_t) x_ld;
    float sum = 0.0f;
    if (vec_in) {
        const int in_dim4 = in_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a + (size_t) r * (size_t) in_dim);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int k4 = tid; k4 < in_dim4; k4 += 256) {
            const float4 av = a4[k4];
            const float4 xv = x4[k4];
            sum = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, sum))));
        }
    } else {
        const float* ar = a + (size_t) r * (size_t) in_dim;
        for (int k = tid; k < in_dim; k += 256) sum = fmaf(ar[k], xr[k], sum);
    }

    __shared__ float s_red[8];
    const float ws = warp_sum_f(sum);
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += s_red[w];
        tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Stage B (decode, rank < 16): block=64 (256 floats/block), grid((out_dim+255)/256, n_tok).
// Zero LDS, zero barriers, 100% coalesced 128-bit float4 on b_eff_t and y, high CU fill!
__global__ void lora_dec_b_vec4_bm1_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff_t,
                                           float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o4 = (int) blockIdx.x * 64 + (int) threadIdx.x;
    const int out_dim4 = out_dim >> 2;
    if (o4 >= out_dim4) return;
    const int t = (int) blockIdx.y;

    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float4* b4 = reinterpret_cast<const float4*>(b_eff_t);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int r = 0; r < rank; ++r) {
        const float s = tr[r];
        const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
        acc.x = fmaf(s, bv.x, acc.x);
        acc.y = fmaf(s, bv.y, acc.y);
        acc.z = fmaf(s, bv.z, acc.z);
        acc.w = fmaf(s, bv.w, acc.w);
    }
    float4* y4 = reinterpret_cast<float4*>(y);
    const size_t idx = (size_t) t * (size_t) (y_ld >> 2) + (size_t) o4;
    float4 cur = y4[idx];
    cur.x += acc.x; cur.y += acc.y; cur.z += acc.z; cur.w += acc.w;
    y4[idx] = cur;
}

// Stage B (decode, rank >= 16): block=64 (256 floats/block), BM=2 tokens/block -> 2x B register reuse + high CU fill!
__global__ void lora_dec_b_vec4_bm2_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff_t,
                                           float* __restrict__ y, int y_ld, int out_dim, int rank, int n_tok) {
    const int o4 = (int) blockIdx.x * 64 + (int) threadIdx.x;
    const int out_dim4 = out_dim >> 2;
    if (o4 >= out_dim4) return;
    const int t0 = (int) blockIdx.y * 2;
    const bool has1 = (t0 + 1 < n_tok);

    const float* tp0 = tmp + (size_t) t0 * (size_t) rank;
    const float4* b4 = reinterpret_cast<const float4*>(b_eff_t);
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (has1) {
#pragma unroll 4
        for (int r = 0; r < rank; ++r) {
            const float s0 = tp0[r];
            const float s1 = tp0[(size_t) rank + (size_t) r];
            const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
            acc0.x = fmaf(s0, bv.x, acc0.x); acc0.y = fmaf(s0, bv.y, acc0.y);
            acc0.z = fmaf(s0, bv.z, acc0.z); acc0.w = fmaf(s0, bv.w, acc0.w);
            acc1.x = fmaf(s1, bv.x, acc1.x); acc1.y = fmaf(s1, bv.y, acc1.y);
            acc1.z = fmaf(s1, bv.z, acc1.z); acc1.w = fmaf(s1, bv.w, acc1.w);
        }
    } else {
#pragma unroll 4
        for (int r = 0; r < rank; ++r) {
            const float s0 = tp0[r];
            const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
            acc0.x = fmaf(s0, bv.x, acc0.x); acc0.y = fmaf(s0, bv.y, acc0.y);
            acc0.z = fmaf(s0, bv.z, acc0.z); acc0.w = fmaf(s0, bv.w, acc0.w);
        }
    }
    float4* y4 = reinterpret_cast<float4*>(y);
    const int y_ld4 = y_ld >> 2;
    {
        const size_t idx = (size_t) t0 * (size_t) y_ld4 + (size_t) o4;
        float4 cur = y4[idx];
        cur.x += acc0.x; cur.y += acc0.y; cur.z += acc0.z; cur.w += acc0.w;
        y4[idx] = cur;
    }
    if (has1) {
        const size_t idx = (size_t) (t0 + 1) * (size_t) y_ld4 + (size_t) o4;
        float4 cur = y4[idx];
        cur.x += acc1.x; cur.y += acc1.y; cur.z += acc1.z; cur.w += acc1.w;
        y4[idx] = cur;
    }
}

// Paired Stage B (decode, shared-expert gate+up & QSA k+v): single launch across grid(nb0 + nb1, n_tok), block=64.
__global__ void lora_dec_b_pair_vec4_kernel(const float* __restrict__ tmp0, const float* __restrict__ b0_t,
                                            float* __restrict__ y0, int y0_ld, int out0, int r0, int nb0,
                                            const float* __restrict__ tmp1, const float* __restrict__ b1_t,
                                            float* __restrict__ y1, int y1_ld, int out1, int r1) {
    const int bx = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const bool is1 = (bx >= nb0);
    const int ob = is1 ? (bx - nb0) : bx;
    const int out_dim = is1 ? out1 : out0;
    const int out_dim4 = out_dim >> 2;
    const int o4 = ob * 64 + (int) threadIdx.x;
    if (o4 >= out_dim4) return;

    const int rank = is1 ? r1 : r0;
    const float* tr = (is1 ? tmp1 : tmp0) + (size_t) t * (size_t) rank;
    const float4* b4 = reinterpret_cast<const float4*>(is1 ? b1_t : b0_t);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int r = 0; r < rank; ++r) {
        const float s = tr[r];
        const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
        acc.x = fmaf(s, bv.x, acc.x);
        acc.y = fmaf(s, bv.y, acc.y);
        acc.z = fmaf(s, bv.z, acc.z);
        acc.w = fmaf(s, bv.w, acc.w);
    }
    float4* y4 = reinterpret_cast<float4*>(is1 ? y1 : y0);
    const int y_ld4 = (is1 ? y1_ld : y0_ld) >> 2;
    const size_t idx = (size_t) t * (size_t) y_ld4 + (size_t) o4;
    float4 cur = y4[idx];
    cur.x += acc.x; cur.y += acc.y; cur.z += acc.z; cur.w += acc.w;
    y4[idx] = cur;
}

// ================================ GDN ALPHA/BETA FUSED LORA + EPILOGUE ================================

__global__ void lora_gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                            const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                            float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                            int n_tok) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Single zero-scratch launch on side_ (or cs): adds kGdnA / kGdnB LoRAs in registers and writes gate_out / beta_out.
// Launch: grid(n_tok), block(256), hv <= 256.
__global__ void lora_gdn_ab_add_epilogue_kernel(const float* __restrict__ x, int x_ld, int in_dim,
                                                const float* __restrict__ alpha, const float* __restrict__ beta,
                                                const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                                const float* __restrict__ a_a, const float* __restrict__ b_a_t, int r_a,
                                                const float* __restrict__ a_b, const float* __restrict__ b_b_t, int r_b,
                                                bool vec_in) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const int in_dim4 = in_dim >> 2;

    __shared__ float s_red[32];
    __shared__ float s_out[4];

    // Alpha + softplus * ssm_a
    {
        float acc_a = (tid < hv) ? alpha[(size_t) t * (size_t) hv + (size_t) tid] : 0.0f;
        for (int r0 = 0; r0 < r_a; r0 += 4) {
            const int nr = min(4, r_a - r0);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (vec_in) {
                const float4* ar0 = reinterpret_cast<const float4*>(a_a + (size_t) (r0 + 0) * (size_t) in_dim);
                const float4* ar1 = (nr > 1) ? ar0 + in_dim4 : nullptr;
                const float4* ar2 = (nr > 2) ? ar1 + in_dim4 : nullptr;
                const float4* ar3 = (nr > 3) ? ar2 + in_dim4 : nullptr;
                for (int k4 = tid; k4 < in_dim4; k4 += 256) {
                    const float4 xv = x4[k4];
                    const float4 a0 = ar0[k4];
                    s0 = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, a0.z, fmaf(xv.w, a0.w, s0))));
                    if (nr > 1) {
                        const float4 a1 = ar1[k4];
                        s1 = fmaf(xv.x, a1.x, fmaf(xv.y, a1.y, fmaf(xv.z, a1.z, fmaf(xv.w, a1.w, s1))));
                    }
                    if (nr > 2) {
                        const float4 a2 = ar2[k4];
                        s2 = fmaf(xv.x, a2.x, fmaf(xv.y, a2.y, fmaf(xv.z, a2.z, fmaf(xv.w, a2.w, s2))));
                    }
                    if (nr > 3) {
                        const float4 a3 = ar3[k4];
                        s3 = fmaf(xv.x, a3.x, fmaf(xv.y, a3.y, fmaf(xv.z, a3.z, fmaf(xv.w, a3.w, s3))));
                    }
                }
            } else {
                const float* ar0 = a_a + (size_t) (r0 + 0) * (size_t) in_dim;
                for (int k = tid; k < in_dim; k += 256) {
                    const float xv = xr[k];
                    s0 = fmaf(xv, ar0[k], s0);
                    if (nr > 1) s1 = fmaf(xv, ar0[(size_t) in_dim + (size_t) k], s1);
                    if (nr > 2) s2 = fmaf(xv, ar0[(size_t) (2 * in_dim) + (size_t) k], s2);
                    if (nr > 3) s3 = fmaf(xv, ar0[(size_t) (3 * in_dim) + (size_t) k], s3);
                }
            }
            block_sum4_256(s0, s1, s2, s3, s_red, s_out);
            if (tid < hv) {
                const float* br = b_a_t + (size_t) r0 * (size_t) hv + (size_t) tid;
                acc_a = fmaf(s0, br[0], acc_a);
                if (nr > 1) acc_a = fmaf(s1, br[hv], acc_a);
                if (nr > 2) acc_a = fmaf(s2, br[2 * hv], acc_a);
                if (nr > 3) acc_a = fmaf(s3, br[3 * hv], acc_a);
            }
        }
        if (tid < hv) {
            const float a = acc_a + dt[tid];
            const float sp = (a > 20.0f) ? a : log1pf(expf(a));
            gate_out[(size_t) t * (size_t) hv + (size_t) tid] = sp * ssm_a[tid];
        }
    }

    // Beta + sigmoid
    {
        float acc_b = (tid < hv) ? beta[(size_t) t * (size_t) hv + (size_t) tid] : 0.0f;
        for (int r0 = 0; r0 < r_b; r0 += 4) {
            const int nr = min(4, r_b - r0);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (vec_in) {
                const float4* ar0 = reinterpret_cast<const float4*>(a_b + (size_t) (r0 + 0) * (size_t) in_dim);
                const float4* ar1 = (nr > 1) ? ar0 + in_dim4 : nullptr;
                const float4* ar2 = (nr > 2) ? ar1 + in_dim4 : nullptr;
                const float4* ar3 = (nr > 3) ? ar2 + in_dim4 : nullptr;
                for (int k4 = tid; k4 < in_dim4; k4 += 256) {
                    const float4 xv = x4[k4];
                    const float4 a0 = ar0[k4];
                    s0 = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, a0.z, fmaf(xv.w, a0.w, s0))));
                    if (nr > 1) {
                        const float4 a1 = ar1[k4];
                        s1 = fmaf(xv.x, a1.x, fmaf(xv.y, a1.y, fmaf(xv.z, a1.z, fmaf(xv.w, a1.w, s1))));
                    }
                    if (nr > 2) {
                        const float4 a2 = ar2[k4];
                        s2 = fmaf(xv.x, a2.x, fmaf(xv.y, a2.y, fmaf(xv.z, a2.z, fmaf(xv.w, a2.w, s2))));
                    }
                    if (nr > 3) {
                        const float4 a3 = ar3[k4];
                        s3 = fmaf(xv.x, a3.x, fmaf(xv.y, a3.y, fmaf(xv.z, a3.z, fmaf(xv.w, a3.w, s3))));
                    }
                }
            } else {
                const float* ar0 = a_b + (size_t) (r0 + 0) * (size_t) in_dim;
                for (int k = tid; k < in_dim; k += 256) {
                    const float xv = xr[k];
                    s0 = fmaf(xv, ar0[k], s0);
                    if (nr > 1) s1 = fmaf(xv, ar0[(size_t) in_dim + (size_t) k], s1);
                    if (nr > 2) s2 = fmaf(xv, ar0[(size_t) (2 * in_dim) + (size_t) k], s2);
                    if (nr > 3) s3 = fmaf(xv, ar0[(size_t) (3 * in_dim) + (size_t) k], s3);
                }
            }
            block_sum4_256(s0, s1, s2, s3, s_red, s_out);
            if (tid < hv) {
                const float* br = b_b_t + (size_t) r0 * (size_t) hv + (size_t) tid;
                acc_b = fmaf(s0, br[0], acc_b);
                if (nr > 1) acc_b = fmaf(s1, br[hv], acc_b);
                if (nr > 2) acc_b = fmaf(s2, br[2 * hv], acc_b);
                if (nr > 3) acc_b = fmaf(s3, br[3 * hv], acc_b);
            }
        }
        if (tid < hv) {
            beta_out[(size_t) t * (size_t) hv + (size_t) tid] = 1.0f / (1.0f + expf(-acc_b));
        }
    }
}

// ================================ PREFILL VECTORIZED DENSE KERNELS ================================

// Stage A: tmp[t, r] = sum_k X[t, k] * A[r, k] reading FP32/FP16/BF16 X directly (zero conversion pass, zero LDS).
// 1 warp per token x up to 8 ranks per warp. Launch: grid((rank+7)/8, ceil(n_tok / (256/warpSize))), block(256).
template <int Fmt>
__global__ void lora_prefill_a_kernel(const void* __restrict__ x, int x_ld, const float* __restrict__ a,
                                      float* __restrict__ tmp, int in_dim, int rank, int n_tok, bool vec_in) {
    const int lane = (int) threadIdx.x & (warpSize - 1);
    const int warp = (int) threadIdx.x / warpSize;
    const int wpb = 256 / warpSize;
    const int t = (int) blockIdx.y * wpb + warp;
    if (t >= n_tok) return;

    const int r0 = (int) blockIdx.x * 8;
    const int nr = min(8, rank - r0);
    if (nr <= 0) return;

    const void* x_row = dev_row_ptr<Fmt>(x, t, x_ld);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (vec_in) {
        const int in_dim4 = in_dim >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(a + (size_t) r0 * (size_t) in_dim);
        if (nr == 8) {
            for (int k4 = lane; k4 < in_dim4; k4 += warpSize) {
                const float4 xv = dev_load_f32x4<Fmt>(x_row, k4);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 av = a4[(size_t) j * (size_t) in_dim4 + (size_t) k4];
                    acc[j] = fmaf(xv.x, av.x, fmaf(xv.y, av.y, fmaf(xv.z, av.z, fmaf(xv.w, av.w, acc[j]))));
                }
            }
        } else if (nr == 4) {
            for (int k4 = lane; k4 < in_dim4; k4 += warpSize) {
                const float4 xv = dev_load_f32x4<Fmt>(x_row, k4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 av = a4[(size_t) j * (size_t) in_dim4 + (size_t) k4];
                    acc[j] = fmaf(xv.x, av.x, fmaf(xv.y, av.y, fmaf(xv.z, av.z, fmaf(xv.w, av.w, acc[j]))));
                }
            }
        } else if (nr == 2) {
            for (int k4 = lane; k4 < in_dim4; k4 += warpSize) {
                const float4 xv = dev_load_f32x4<Fmt>(x_row, k4);
                const float4 a0 = a4[k4];
                const float4 a1 = a4[(size_t) in_dim4 + (size_t) k4];
                acc[0] = fmaf(xv.x, a0.x, fmaf(xv.y, a0.y, fmaf(xv.z, a0.z, fmaf(xv.w, a0.w, acc[0]))));
                acc[1] = fmaf(xv.x, a1.x, fmaf(xv.y, a1.y, fmaf(xv.z, a1.z, fmaf(xv.w, a1.w, acc[1]))));
            }
        } else {
            for (int k4 = lane; k4 < in_dim4; k4 += warpSize) {
                const float4 xv = dev_load_f32x4<Fmt>(x_row, k4);
                for (int j = 0; j < nr; ++j) {
                    const float4 av = a4[(size_t) j * (size_t) in_dim4 + (size_t) k4];
                    acc[j] = fmaf(xv.x, av.x, fmaf(xv.y, av.y, fmaf(xv.z, av.z, fmaf(xv.w, av.w, acc[j]))));
                }
            }
        }
    } else {
        const float* ar = a + (size_t) r0 * (size_t) in_dim;
        for (int k = lane; k < in_dim; k += warpSize) {
            const float xv = dev_load_f32<Fmt>(x_row, k);
            for (int j = 0; j < nr; ++j) {
                acc[j] = fmaf(xv, ar[(size_t) j * (size_t) in_dim + (size_t) k], acc[j]);
            }
        }
    }

    float* out_row = tmp + (size_t) t * (size_t) rank + (size_t) r0;
    for (int j = 0; j < nr; ++j) {
        const float tot = warp_sum_f(acc[j]);
        if (lane == 0) out_row[j] = tot;
    }
}

// Stage B (vectorized): y[t, o] += sum_r tmp[t, r] * b_eff_t[r, o]
// BM = 4 tokens/block x 1024 floats/block (256 threads x float4), zero LDS, zero barriers.
__global__ void lora_prefill_b_vec4_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff_t,
                                           float* __restrict__ y, int y_ld, int out_dim, int rank, int n_tok) {
    const int o4 = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int out_dim4 = out_dim >> 2;
    if (o4 >= out_dim4) return;
    const int t0 = (int) blockIdx.y * 4;
    const int nt = min(4, n_tok - t0);
    if (nt <= 0) return;

    const float4* b4 = reinterpret_cast<const float4*>(b_eff_t);
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc3 = make_float4(0.f, 0.f, 0.f, 0.f);

    const float* tp0 = tmp + (size_t) t0 * (size_t) rank;
    if (nt == 4) {
        for (int r = 0; r < rank; ++r) {
            const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
            const float s0 = tp0[r];
            const float s1 = tp0[(size_t) rank + (size_t) r];
            const float s2 = tp0[(size_t) (2 * rank) + (size_t) r];
            const float s3 = tp0[(size_t) (3 * rank) + (size_t) r];
            acc0.x = fmaf(s0, bv.x, acc0.x); acc0.y = fmaf(s0, bv.y, acc0.y);
            acc0.z = fmaf(s0, bv.z, acc0.z); acc0.w = fmaf(s0, bv.w, acc0.w);
            acc1.x = fmaf(s1, bv.x, acc1.x); acc1.y = fmaf(s1, bv.y, acc1.y);
            acc1.z = fmaf(s1, bv.z, acc1.z); acc1.w = fmaf(s1, bv.w, acc1.w);
            acc2.x = fmaf(s2, bv.x, acc2.x); acc2.y = fmaf(s2, bv.y, acc2.y);
            acc2.z = fmaf(s2, bv.z, acc2.z); acc2.w = fmaf(s2, bv.w, acc2.w);
            acc3.x = fmaf(s3, bv.x, acc3.x); acc3.y = fmaf(s3, bv.y, acc3.y);
            acc3.z = fmaf(s3, bv.z, acc3.z); acc3.w = fmaf(s3, bv.w, acc3.w);
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            const float4 bv = b4[(size_t) r * (size_t) out_dim4 + (size_t) o4];
            const float s0 = tp0[r];
            acc0.x = fmaf(s0, bv.x, acc0.x); acc0.y = fmaf(s0, bv.y, acc0.y);
            acc0.z = fmaf(s0, bv.z, acc0.z); acc0.w = fmaf(s0, bv.w, acc0.w);
            if (nt > 1) {
                const float s1 = tp0[(size_t) rank + (size_t) r];
                acc1.x = fmaf(s1, bv.x, acc1.x); acc1.y = fmaf(s1, bv.y, acc1.y);
                acc1.z = fmaf(s1, bv.z, acc1.z); acc1.w = fmaf(s1, bv.w, acc1.w);
            }
            if (nt > 2) {
                const float s2 = tp0[(size_t) (2 * rank) + (size_t) r];
                acc2.x = fmaf(s2, bv.x, acc2.x); acc2.y = fmaf(s2, bv.y, acc2.y);
                acc2.z = fmaf(s2, bv.z, acc2.z); acc2.w = fmaf(s2, bv.w, acc2.w);
            }
        }
    }

    float4* y4 = reinterpret_cast<float4*>(y);
    const int y_ld4 = y_ld >> 2;
    auto add_store = [&](int i, const float4& a) {
        const size_t idx = (size_t) (t0 + i) * (size_t) y_ld4 + (size_t) o4;
        float4 cur = y4[idx];
        cur.x += a.x; cur.y += a.y; cur.z += a.z; cur.w += a.w;
        y4[idx] = cur;
    };
    add_store(0, acc0);
    if (nt > 1) add_store(1, acc1);
    if (nt > 2) add_store(2, acc2);
    if (nt > 3) add_store(3, acc3);
}

// Stage B scalar fallback (unaligned y or odd out_dim / y_ld), still coalesced on b_eff_t[r, o].
__global__ void lora_prefill_b_scalar_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff_t,
                                             float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(tr[r], b_eff_t[(size_t) r * (size_t) out_dim + (size_t) o], acc);
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// ================================ 3D ROUTED-EXPERT DOWN_PROJ KERNELS ================================

template <bool DmF16>
__device__ __forceinline__ void moe_add_store_4(void* dm_base, int row, int n_embd, int o4, const float4& acc) {
    const int n_embd4 = n_embd >> 2;
    const size_t idx = (size_t) row * (size_t) n_embd4 + (size_t) o4;
    if constexpr (DmF16) {
        uint2* dm2 = reinterpret_cast<uint2*>(dm_base);
        const uint2 cur = dm2[idx];
        const float v0 = dev_f32_from_f16((uint16_t) (cur.x & 0xFFFFu)) + acc.x;
        const float v1 = dev_f32_from_f16((uint16_t) (cur.x >> 16)) + acc.y;
        const float v2 = dev_f32_from_f16((uint16_t) (cur.y & 0xFFFFu)) + acc.z;
        const float v3 = dev_f32_from_f16((uint16_t) (cur.y >> 16)) + acc.w;
        const uint32_t lo = (uint32_t) dev_f16_sat(v0) | ((uint32_t) dev_f16_sat(v1) << 16);
        const uint32_t hi = (uint32_t) dev_f16_sat(v2) | ((uint32_t) dev_f16_sat(v3) << 16);
        dm2[idx] = make_uint2(lo, hi);
    } else {
        float4* dm4 = reinterpret_cast<float4*>(dm_base);
        float4 cur = dm4[idx];
        cur.x += acc.x; cur.y += acc.y; cur.z += acc.z; cur.w += acc.w;
        dm4[idx] = cur;
    }
}

// Single-row vectorized routed-expert down_proj LoRA apply (decode Q8_1 & prefill boundary/fallback rows).
template <bool DmF16>
__device__ __forceinline__ void moe_down_apply_row(int e, const uint16_t* __restrict__ a_f16,
                                                   const uint16_t* __restrict__ b_eff_f16_t, int n_ff, int n_embd,
                                                   int rank, const float* s_h, float* s_tmp, float* s_red, float* s_out,
                                                   void* dm_base, int out_row_idx) {
    const int tid = (int) threadIdx.x;
    const uint16_t* ae = a_f16 + (size_t) e * (size_t) rank * (size_t) n_ff;
    const bool even_ff = ((n_ff & 1) == 0);

    for (int r0 = 0; r0 < rank; r0 += 4) {
        const int nr = min(4, rank - r0);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (even_ff) {
            const int n_ff2 = n_ff >> 1;
            const float2* sh2 = reinterpret_cast<const float2*>(s_h);
            const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(ae + (size_t) r0 * (size_t) n_ff);
            for (int k2 = tid; k2 < n_ff2; k2 += 256) {
                const float2 hv = sh2[k2];
                const uint32_t u0 = ar0[k2];
                s0 = fmaf(hv.x, dev_f32_from_f16((uint16_t) (u0 & 0xFFFFu)),
                          fmaf(hv.y, dev_f32_from_f16((uint16_t) (u0 >> 16)), s0));
                if (nr > 1) {
                    const uint32_t u1 = ar0[(size_t) n_ff2 + (size_t) k2];
                    s1 = fmaf(hv.x, dev_f32_from_f16((uint16_t) (u1 & 0xFFFFu)),
                              fmaf(hv.y, dev_f32_from_f16((uint16_t) (u1 >> 16)), s1));
                }
                if (nr > 2) {
                    const uint32_t u2 = ar0[(size_t) (2 * n_ff2) + (size_t) k2];
                    s2 = fmaf(hv.x, dev_f32_from_f16((uint16_t) (u2 & 0xFFFFu)),
                              fmaf(hv.y, dev_f32_from_f16((uint16_t) (u2 >> 16)), s2));
                }
                if (nr > 3) {
                    const uint32_t u3 = ar0[(size_t) (3 * n_ff2) + (size_t) k2];
                    s3 = fmaf(hv.x, dev_f32_from_f16((uint16_t) (u3 & 0xFFFFu)),
                              fmaf(hv.y, dev_f32_from_f16((uint16_t) (u3 >> 16)), s3));
                }
            }
        } else {
            const uint16_t* ar0 = ae + (size_t) r0 * (size_t) n_ff;
            for (int k = tid; k < n_ff; k += 256) {
                const float hv = s_h[k];
                s0 = fmaf(hv, dev_f32_from_f16(ar0[k]), s0);
                if (nr > 1) s1 = fmaf(hv, dev_f32_from_f16(ar0[(size_t) n_ff + (size_t) k]), s1);
                if (nr > 2) s2 = fmaf(hv, dev_f32_from_f16(ar0[(size_t) (2 * n_ff) + (size_t) k]), s2);
                if (nr > 3) s3 = fmaf(hv, dev_f32_from_f16(ar0[(size_t) (3 * n_ff) + (size_t) k]), s3);
            }
        }
        block_sum4_256(s0, s1, s2, s3, s_red, s_out);
        if (tid == 0) {
            s_tmp[r0 + 0] = s0;
            if (nr > 1) s_tmp[r0 + 1] = s1;
            if (nr > 2) s_tmp[r0 + 2] = s2;
            if (nr > 3) s_tmp[r0 + 3] = s3;
        }
    }
    __syncthreads();

    const uint16_t* be = b_eff_f16_t + (size_t) e * (size_t) rank * (size_t) n_embd;
    const bool vec_embd = ((n_embd & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(dm_base) & (DmF16 ? 7u : 15u)) == 0);
    if (vec_embd) {
        const int n_embd4 = n_embd >> 2;
        const uint2* be4 = reinterpret_cast<const uint2*>(be);
        for (int o4 = tid; o4 < n_embd4; o4 += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int r = 0; r < rank; ++r) {
                const float tr = s_tmp[r];
                const uint2 bv = be4[(size_t) r * (size_t) n_embd4 + (size_t) o4];
                acc.x = fmaf(tr, dev_f32_from_f16((uint16_t) (bv.x & 0xFFFFu)), acc.x);
                acc.y = fmaf(tr, dev_f32_from_f16((uint16_t) (bv.x >> 16)), acc.y);
                acc.z = fmaf(tr, dev_f32_from_f16((uint16_t) (bv.y & 0xFFFFu)), acc.z);
                acc.w = fmaf(tr, dev_f32_from_f16((uint16_t) (bv.y >> 16)), acc.w);
            }
            moe_add_store_4<DmF16>(dm_base, out_row_idx, n_embd, o4, acc);
        }
    } else {
        for (int o = tid; o < n_embd; o += 256) {
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) {
                acc = fmaf(s_tmp[r], dev_f32_from_f16(be[(size_t) r * (size_t) n_embd + (size_t) o]), acc);
            }
            if constexpr (DmF16) {
                uint16_t* dst = static_cast<uint16_t*>(dm_base) + (size_t) out_row_idx * (size_t) n_embd + (size_t) o;
                *dst = dev_f16_sat(dev_f32_from_f16(*dst) + acc);
            } else {
                float* dst = static_cast<float*>(dm_base) + (size_t) out_row_idx * (size_t) n_embd + (size_t) o;
                *dst += acc;
            }
        }
    }
}

// 4-row same-expert fast path for prefill: reads A[e] and B_eff_f16_t[e] ONCE across all 4 rows (4x weight reuse).
template <bool DmF16>
__device__ __forceinline__ void moe_down_apply_4rows(int e, const uint16_t* __restrict__ a_f16,
                                                     const uint16_t* __restrict__ b_eff_f16_t, int n_ff, int n_embd,
                                                     int rank, const float* s_h, float* s_tmp, float* s_red,
                                                     float* s_out, void* dm_base, int r_base) {
    const int tid = (int) threadIdx.x;
    const int n_ff2 = n_ff >> 1;
    const float2* sh0 = reinterpret_cast<const float2*>(s_h);
    const float2* sh1 = sh0 + n_ff2;
    const float2* sh2 = sh1 + n_ff2;
    const float2* sh3 = sh2 + n_ff2;
    const uint16_t* ae = a_f16 + (size_t) e * (size_t) rank * (size_t) n_ff;

    for (int r = 0; r < rank; ++r) {
        const uint32_t* ar2 = reinterpret_cast<const uint32_t*>(ae + (size_t) r * (size_t) n_ff);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k2 = tid; k2 < n_ff2; k2 += 256) {
            const uint32_t av = ar2[k2];
            const float a0 = dev_f32_from_f16((uint16_t) (av & 0xFFFFu));
            const float a1 = dev_f32_from_f16((uint16_t) (av >> 16));
            const float2 h0 = sh0[k2];
            const float2 h1 = sh1[k2];
            const float2 h2 = sh2[k2];
            const float2 h3 = sh3[k2];
            s0 = fmaf(h0.x, a0, fmaf(h0.y, a1, s0));
            s1 = fmaf(h1.x, a0, fmaf(h1.y, a1, s1));
            s2 = fmaf(h2.x, a0, fmaf(h2.y, a1, s2));
            s3 = fmaf(h3.x, a0, fmaf(h3.y, a1, s3));
        }
        block_sum4_256(s0, s1, s2, s3, s_red, s_out);
        if (tid == 0) {
            s_tmp[0 * rank + r] = s0;
            s_tmp[1 * rank + r] = s1;
            s_tmp[2 * rank + r] = s2;
            s_tmp[3 * rank + r] = s3;
        }
    }
    __syncthreads();

    const int n_embd4 = n_embd >> 2;
    const uint2* be4 = reinterpret_cast<const uint2*>(b_eff_f16_t + (size_t) e * (size_t) rank * (size_t) n_embd);
    for (int o4 = tid; o4 < n_embd4; o4 += 256) {
        float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 acc2 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 acc3 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int r = 0; r < rank; ++r) {
            const uint2 bv = be4[(size_t) r * (size_t) n_embd4 + (size_t) o4];
            const float b0 = dev_f32_from_f16((uint16_t) (bv.x & 0xFFFFu));
            const float b1 = dev_f32_from_f16((uint16_t) (bv.x >> 16));
            const float b2 = dev_f32_from_f16((uint16_t) (bv.y & 0xFFFFu));
            const float b3 = dev_f32_from_f16((uint16_t) (bv.y >> 16));
            const float t0 = s_tmp[0 * rank + r];
            const float t1 = s_tmp[1 * rank + r];
            const float t2 = s_tmp[2 * rank + r];
            const float t3 = s_tmp[3 * rank + r];
            acc0.x = fmaf(t0, b0, acc0.x); acc0.y = fmaf(t0, b1, acc0.y);
            acc0.z = fmaf(t0, b2, acc0.z); acc0.w = fmaf(t0, b3, acc0.w);
            acc1.x = fmaf(t1, b0, acc1.x); acc1.y = fmaf(t1, b1, acc1.y);
            acc1.z = fmaf(t1, b2, acc1.z); acc1.w = fmaf(t1, b3, acc1.w);
            acc2.x = fmaf(t2, b0, acc2.x); acc2.y = fmaf(t2, b1, acc2.y);
            acc2.z = fmaf(t2, b2, acc2.z); acc2.w = fmaf(t2, b3, acc2.w);
            acc3.x = fmaf(t3, b0, acc3.x); acc3.y = fmaf(t3, b1, acc3.y);
            acc3.z = fmaf(t3, b2, acc3.z); acc3.w = fmaf(t3, b3, acc3.w);
        }
        moe_add_store_4<DmF16>(dm_base, r_base + 0, n_embd, o4, acc0);
        moe_add_store_4<DmF16>(dm_base, r_base + 1, n_embd, o4, acc1);
        moe_add_store_4<DmF16>(dm_base, r_base + 2, n_embd, o4, acc2);
        moe_add_store_4<DmF16>(dm_base, r_base + 3, n_embd, o4, acc3);
    }
}

// Decode kernel: reads Q8_1 hq[i] for grouped entry i in [grp_start[0], grp_start[n_groups[0]]).
__global__ void lora_moe_down_q8_1_kernel(const LoraQ81Block* __restrict__ hq, const int32_t* __restrict__ grp_start,
                                          const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                          const int32_t* __restrict__ ids, const uint16_t* __restrict__ a_f16,
                                          const uint16_t* __restrict__ b_eff_f16_t, int n_expert, int n_ff, int n_embd,
                                          int rank, float* __restrict__ out) {
    const int ng = n_groups[0];
    if (ng <= 0) return;
    const int ent_lo = grp_start[0];
    const int ent_hi = grp_start[ng];
    const int i = ent_lo + (int) blockIdx.x;
    if (i >= ent_hi) return;

    const int dst = ent_dst[i];
    const int e = ids[dst];
    if (e < 0 || e >= n_expert) return;

    extern __shared__ float smem_dyn[];
    float* s_h = smem_dyn;
    float* s_tmp = smem_dyn + n_ff;
    __shared__ float s_red[32];
    __shared__ float s_out[4];

    const int tid = (int) threadIdx.x;
    const int nb = n_ff >> 5;
    const LoraQ81Block* row_blk = hq + (size_t) i * (size_t) nb;
    if ((n_ff & 3) == 0) {
        const int n_ff4 = n_ff >> 2;
        float4* sh4 = reinterpret_cast<float4*>(s_h);
        for (int k4 = tid; k4 < n_ff4; k4 += 256) {
            const int b = k4 >> 3;
            const int j = (k4 & 7) << 2;
            const float d = dev_f32_from_f16(row_blk[b].d_f16);
            uint32_t q4;
            __builtin_memcpy(&q4, row_blk[b].qs + j, 4);
            sh4[k4] = make_float4(d * (float) (int8_t) (q4 & 0xFFu), d * (float) (int8_t) ((q4 >> 8) & 0xFFu),
                                  d * (float) (int8_t) ((q4 >> 16) & 0xFFu), d * (float) (int8_t) ((q4 >> 24) & 0xFFu));
        }
    } else {
        for (int k = tid; k < n_ff; k += 256) {
            const int b = k >> 5;
            const int j = k & 31;
            const float d = dev_f32_from_f16(row_blk[b].d_f16);
            s_h[k] = d * (float) row_blk[b].qs[j];
        }
    }
    __syncthreads();
    moe_down_apply_row<false>(e, a_f16, b_eff_f16_t, n_ff, n_embd, rank, s_h, s_tmp, s_red, s_out, out, dst);
}

template <int Fmt>
__device__ __forceinline__ void load_prefill_h_row(const void* h_base, int row, int n_ff, float* s_h) {
    const int tid = (int) threadIdx.x;
    if constexpr (Fmt == 0) {
        const float* hr = static_cast<const float*>(h_base) + (size_t) row * (size_t) n_ff;
        if ((n_ff & 3) == 0 && (reinterpret_cast<uintptr_t>(hr) & 15u) == 0) {
            const int n_ff4 = n_ff >> 2;
            const float4* h4 = reinterpret_cast<const float4*>(hr);
            float4* d4 = reinterpret_cast<float4*>(s_h);
            for (int k4 = tid; k4 < n_ff4; k4 += 256) d4[k4] = h4[k4];
        } else {
            for (int k = tid; k < n_ff; k += 256) s_h[k] = hr[k];
        }
    } else if constexpr (Fmt == 1) {
        const uint16_t* hr = static_cast<const uint16_t*>(h_base) + (size_t) row * (size_t) n_ff;
        if ((n_ff & 3) == 0 && (reinterpret_cast<uintptr_t>(hr) & 7u) == 0) {
            const int n_ff4 = n_ff >> 2;
            const uint2* h2 = reinterpret_cast<const uint2*>(hr);
            float4* d4 = reinterpret_cast<float4*>(s_h);
            for (int k4 = tid; k4 < n_ff4; k4 += 256) {
                const uint2 u = h2[k4];
                d4[k4] = make_float4(dev_f32_from_f16((uint16_t) (u.x & 0xFFFFu)),
                                     dev_f32_from_f16((uint16_t) (u.x >> 16)),
                                     dev_f32_from_f16((uint16_t) (u.y & 0xFFFFu)),
                                     dev_f32_from_f16((uint16_t) (u.y >> 16)));
            }
        } else {
            for (int k = tid; k < n_ff; k += 256) s_h[k] = dev_f32_from_f16(hr[k]);
        }
    } else {
        constexpr int kAB = 80;
        const int row_bytes = (n_ff >> 6) * kAB;
        const uint8_t* hr = static_cast<const uint8_t*>(h_base) + (size_t) row * (size_t) row_bytes;
        const int n_ff4 = n_ff >> 2;
        float4* d4 = reinterpret_cast<float4*>(s_h);
        for (int k4 = tid; k4 < n_ff4; k4 += 256) {
            const int blk64 = k4 >> 4;
            const int j = (k4 & 15) << 2;
            const uint8_t* bp = hr + blk64 * kAB;
            uint32_t q4;
            __builtin_memcpy(&q4, bp + j, 4);
            float d = 0.0f;
            __builtin_memcpy(&d, bp + ((j < 32) ? 64 : 68), 4);
            d4[k4] = make_float4(d * (float) (int8_t) (q4 & 0xFFu), d * (float) (int8_t) ((q4 >> 8) & 0xFFu),
                                 d * (float) (int8_t) ((q4 >> 16) & 0xFFu), d * (float) (int8_t) ((q4 >> 24) & 0xFFu));
        }
    }
}

template <int Fmt>
__device__ __forceinline__ void load_prefill_h_4rows(const void* h_base, int r_base, int n_ff, float* s_h) {
    const int tid = (int) threadIdx.x;
    const int n_ff4 = n_ff >> 2;
    const int total4 = 4 * n_ff4;
    float4* d4 = reinterpret_cast<float4*>(s_h);
    if constexpr (Fmt == 0) {
        const float4* h4 =
            reinterpret_cast<const float4*>(static_cast<const float*>(h_base) + (size_t) r_base * (size_t) n_ff);
        for (int idx = tid; idx < total4; idx += 256) d4[idx] = h4[idx];
    } else if constexpr (Fmt == 1) {
        const uint2* h2 =
            reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(h_base) + (size_t) r_base * (size_t) n_ff);
        for (int idx = tid; idx < total4; idx += 256) {
            const uint2 u = h2[idx];
            d4[idx] = make_float4(dev_f32_from_f16((uint16_t) (u.x & 0xFFFFu)),
                                  dev_f32_from_f16((uint16_t) (u.x >> 16)),
                                  dev_f32_from_f16((uint16_t) (u.y & 0xFFFFu)),
                                  dev_f32_from_f16((uint16_t) (u.y >> 16)));
        }
    } else {
        constexpr int kAB = 80;
        const int row_bytes = (n_ff >> 6) * kAB;
        const uint8_t* h0 = static_cast<const uint8_t*>(h_base) + (size_t) r_base * (size_t) row_bytes;
        for (int idx = tid; idx < total4; idx += 256) {
            const int ri = idx / n_ff4;
            const int k4 = idx - ri * n_ff4;
            const int blk64 = k4 >> 4;
            const int j = (k4 & 15) << 2;
            const uint8_t* bp = h0 + (size_t) ri * (size_t) row_bytes + (size_t) blk64 * kAB;
            uint32_t q4;
            __builtin_memcpy(&q4, bp + j, 4);
            float d = 0.0f;
            __builtin_memcpy(&d, bp + ((j < 32) ? 64 : 68), 4);
            d4[idx] = make_float4(d * (float) (int8_t) (q4 & 0xFFu), d * (float) (int8_t) ((q4 >> 8) & 0xFFu),
                                  d * (float) (int8_t) ((q4 >> 16) & 0xFFu), d * (float) (int8_t) ((q4 >> 24) & 0xFFu));
        }
    }
}

template <int Fmt>
__global__ void lora_moe_down_single_kernel(const void* __restrict__ h, int expert_id, int n_rows,
                                            const uint16_t* __restrict__ a_f16,
                                            const uint16_t* __restrict__ b_eff_f16_t, int n_ff, int n_embd, int rank,
                                            float* __restrict__ dm, bool use_4row) {
    extern __shared__ float smem_dyn[];
    const int step = use_4row ? 4 : 1;
    float* s_h = smem_dyn;
    float* s_tmp = smem_dyn + step * n_ff;
    __shared__ float s_red[32];
    __shared__ float s_out[4];

    for (int r = (int) blockIdx.x * step; r < n_rows; r += (int) gridDim.x * step) {
        if (use_4row && r + 3 < n_rows) {
            load_prefill_h_4rows<Fmt>(h, r, n_ff, s_h);
            __syncthreads();
            moe_down_apply_4rows<false>(expert_id, a_f16, b_eff_f16_t, n_ff, n_embd, rank, s_h, s_tmp, s_red, s_out,
                                        dm, r);
            __syncthreads();
        } else {
            const int cnt = min(step, n_rows - r);
            for (int i = 0; i < cnt; ++i) {
                load_prefill_h_row<Fmt>(h, r + i, n_ff, s_h);
                __syncthreads();
                moe_down_apply_row<false>(expert_id, a_f16, b_eff_f16_t, n_ff, n_embd, rank, s_h, s_tmp, s_red, s_out,
                                          dm, r + i);
                __syncthreads();
            }
        }
    }
}

template <int Fmt, bool DmF16>
__global__ void lora_moe_down_grouped_kernel(const void* __restrict__ h, const int32_t* __restrict__ bounds,
                                             int n_groups, int expert_offset, LoraExpIdBatch batch_ids,
                                             const uint16_t* __restrict__ a_f16,
                                             const uint16_t* __restrict__ b_eff_f16_t, int n_expert, int n_ff,
                                             int n_embd, int rank, void* __restrict__ dm, bool use_4row) {
    if (n_groups <= 0) return;
    const int r_lo = bounds[0];
    const int r_hi = bounds[n_groups];
    const int n_rows = r_hi - r_lo;
    if (n_rows <= 0) return;

    extern __shared__ float smem_dyn[];
    const int step = use_4row ? 4 : 1;
    float* s_h = smem_dyn;
    float* s_tmp = smem_dyn + step * n_ff;
    __shared__ float s_red[32];
    __shared__ float s_out[4];

    for (int idx = (int) blockIdx.x * step; idx < n_rows; idx += (int) gridDim.x * step) {
        const int r0 = r_lo + idx;
        int lo = 0, hi = n_groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r0) lo = mid;
            else hi = mid;
        }
        if (use_4row && idx + 3 < n_rows && r0 + 3 < bounds[lo + 1]) {
            const int e = (batch_ids.count > 0) ? batch_ids.ids[lo] : (expert_offset + lo);
            if (e >= 0 && e < n_expert) {
                load_prefill_h_4rows<Fmt>(h, r0, n_ff, s_h);
                __syncthreads();
                moe_down_apply_4rows<DmF16>(e, a_f16, b_eff_f16_t, n_ff, n_embd, rank, s_h, s_tmp, s_red, s_out, dm,
                                            r0);
                __syncthreads();
            }
        } else {
            const int cnt = min(step, n_rows - idx);
            int g = lo;
            for (int i = 0; i < cnt; ++i) {
                const int r = r0 + i;
                while (g + 1 < n_groups && bounds[g + 1] <= r) ++g;
                const int e = (batch_ids.count > 0) ? batch_ids.ids[g] : (expert_offset + g);
                if (e < 0 || e >= n_expert) continue;
                load_prefill_h_row<Fmt>(h, r, n_ff, s_h);
                __syncthreads();
                moe_down_apply_row<DmF16>(e, a_f16, b_eff_f16_t, n_ff, n_embd, rank, s_h, s_tmp, s_red, s_out, dm, r);
                __syncthreads();
            }
        }
    }
}

// ================================ UPLOAD & DISPATCH HELPERS ================================

bool upload_bundle_to_store(LoraDeviceStore& st, int dev, const strata::core::LoraHostBundle& bundle, std::string& err) {
    st.reset();
    st.device = dev;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.warpSize > 0) {
        st.warp_size = prop.warpSize;
    } else {
        st.warp_size = 32;
    }
    if (bundle.empty()) {
        st.ready = true;
        return true;
    }

    const size_t n_dense = bundle.dense.size();
    st.dense.resize(n_dense);
    for (size_t i = 0; i < n_dense; ++i) {
        const auto& src = bundle.dense[i];
        if (!src.valid()) continue;
        auto& dst = st.dense[i];
        dst.a = st.upload_f32(src.a, err);
        if (!dst.a) { st.reset(); return false; }
        dst.b_eff = st.upload_f32_transposed(src.b_eff, src.out_dim, src.rank, err);
        if (!dst.b_eff) { st.reset(); return false; }
        dst.in_dim = src.in_dim;
        dst.out_dim = src.out_dim;
        dst.rank = src.rank;
    }

    if (bundle.lm_head.valid()) {
        st.lm_head.a = st.upload_f32(bundle.lm_head.a, err);
        if (!st.lm_head.a) { st.reset(); return false; }
        st.lm_head.b_eff =
            st.upload_f32_transposed(bundle.lm_head.b_eff, bundle.lm_head.out_dim, bundle.lm_head.rank, err);
        if (!st.lm_head.b_eff) { st.reset(); return false; }
        st.lm_head.in_dim = bundle.lm_head.in_dim;
        st.lm_head.out_dim = bundle.lm_head.out_dim;
        st.lm_head.rank = bundle.lm_head.rank;
    }

    const size_t n_layers = bundle.moe_down.size();
    st.moe_down.resize(n_layers);
    for (size_t l = 0; l < n_layers; ++l) {
        const auto& src = bundle.moe_down[l];
        if (!src.valid()) continue;
        auto& dst = st.moe_down[l];
        dst.a_f16 = st.upload_f16_from_f32(src.a, err);
        if (!dst.a_f16) { st.reset(); return false; }
        dst.b_eff_f16 = st.upload_moe_b_f16_transposed(src.b_eff, src.n_expert, src.n_embd, src.rank, err);
        if (!dst.b_eff_f16) { st.reset(); return false; }
        dst.n_expert = src.n_expert;
        dst.n_ff = src.n_ff;
        dst.n_embd = src.n_embd;
        dst.rank = src.rank;
    }

    st.max_rank = std::max(1, bundle.max_dense_rank);
    if (bundle.total_dense_hooks > 0 || bundle.lm_head.valid()) {
        const size_t row_bytes = (size_t) st.max_rank * sizeof(float);
        const size_t dec_slot_bytes = (size_t) (2 * kDecodeMaxTok) * row_bytes;
        for (int s = 0; s < 3; ++s) {
            st.d_dec_tmp[s] = static_cast<float*>(st.alloc_dev(dec_slot_bytes, err));
            if (!st.d_dec_tmp[s]) { st.reset(); return false; }
        }
        int chunk = (int) std::min<size_t>(8192ull, std::max<size_t>(256ull, kMaxPfTmpBytes / row_bytes));
        chunk = (chunk / 4) * 4;
        if (chunk < 4) chunk = 4;
        st.pf_chunk_tok = chunk;
        st.d_pf_tmp = static_cast<float*>(st.alloc_dev((size_t) st.pf_chunk_tok * row_bytes, err));
        if (!st.d_pf_tmp) {
            st.reset();
            return false;
        }
    }

    st.ready = true;
    return true;
}

template <int Fmt>
void run_dense(const LoraDenseDev* lp, const void* x, int x_ld, float* y, int y_ld, int n_tok, int dec_slot,
               void* stream) {
    if (!lp || !lp->valid() || n_tok <= 0) return;
    LoraDeviceStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool vec_in = is_vec_in<Fmt>(x, lp->in_dim, x_ld);
    const bool vec_out = is_vec_out(y, lp->out_dim, y_ld);

    // High-CU 2-stage decode path with dedicated per-stream scratch (100% concurrent-stream safe across cs/side2_/sh_cs_).
    if (n_tok <= kDecodeMaxTok && lp->out_dim <= kDecodeMaxOut) {
        float* tmp = st.d_dec_tmp[dec_slot];
        if (lp->rank >= 16 && n_tok > 1) {
            auto launch_a = [&](auto max_t_tag) {
                constexpr int kMaxT = decltype(max_t_tag)::value;
                const dim3 grid_a((unsigned) lp->rank, (unsigned) ((n_tok + kMaxT - 1) / kMaxT));
                lora_dec_a_multi_kernel<Fmt, kMaxT><<<grid_a, 256, 0, cs>>>(x, x_ld, lp->a, tmp, lp->in_dim, lp->rank,
                                                                            n_tok, vec_in);
            };
            if (n_tok <= 4) launch_a(std::integral_constant<int, 4>{});
            else launch_a(std::integral_constant<int, 8>{});
        } else {
            const unsigned bdim = (vec_in && lp->in_dim <= 512 && st.warp_size <= 32) ? 128u : 256u;
            const dim3 grid_a((unsigned) lp->rank, (unsigned) n_tok);
            lora_dec_a_1tok_kernel<Fmt><<<grid_a, bdim, 0, cs>>>(x, x_ld, lp->a, tmp, lp->in_dim, lp->rank, vec_in);
        }

        if (vec_out) {
            const unsigned nb = (unsigned) ((lp->out_dim + 255) / 256);
            if (lp->rank >= 16 && n_tok > 1) {
                const dim3 grid_b(nb, (unsigned) ((n_tok + 1) / 2));
                lora_dec_b_vec4_bm2_kernel<<<grid_b, 64, 0, cs>>>(tmp, lp->b_eff, y, y_ld, lp->out_dim, lp->rank,
                                                                  n_tok);
            } else {
                const dim3 grid_b(nb, (unsigned) n_tok);
                lora_dec_b_vec4_bm1_kernel<<<grid_b, 64, 0, cs>>>(tmp, lp->b_eff, y, y_ld, lp->out_dim, lp->rank);
            }
        } else {
            const dim3 grid_b((unsigned) ((lp->out_dim + 255) / 256), (unsigned) n_tok);
            lora_prefill_b_scalar_kernel<<<grid_b, 256, 0, cs>>>(tmp, lp->b_eff, y, y_ld, lp->out_dim, lp->rank);
        }
        return;
    }

    // Vectorized 2-stage prefill / lm_head path (reads FP32/FP16/BF16 X directly, zero hipBLAS/cuBLAS).
    const int chunk = std::max(4, st.pf_chunk_tok);
    const int wpb = std::max(1, 256 / st.warp_size);
    for (int t0 = 0; t0 < n_tok; t0 += chunk) {
        const int nt = std::min(chunk, n_tok - t0);
        const void* xp = (Fmt == 0)
                             ? static_cast<const void*>(static_cast<const float*>(x) + (size_t) t0 * (size_t) x_ld)
                             : static_cast<const void*>(static_cast<const uint16_t*>(x) + (size_t) t0 * (size_t) x_ld);
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        const dim3 grid_a((unsigned) ((lp->rank + 7) / 8), (unsigned) ((nt + wpb - 1) / wpb));
        lora_prefill_a_kernel<Fmt><<<grid_a, 256, 0, cs>>>(xp, x_ld, lp->a, st.d_pf_tmp, lp->in_dim, lp->rank, nt,
                                                           vec_in);
        if (vec_out) {
            const dim3 grid_b((unsigned) ((lp->out_dim + 1023) / 1024), (unsigned) ((nt + 3) / 4));
            lora_prefill_b_vec4_kernel<<<grid_b, 256, 0, cs>>>(st.d_pf_tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank,
                                                               nt);
        } else {
            const dim3 grid_b((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt);
            lora_prefill_b_scalar_kernel<<<grid_b, 256, 0, cs>>>(st.d_pf_tmp, lp->b_eff, yp, y_ld, lp->out_dim,
                                                                 lp->rank);
        }
    }
}

}  // namespace

const LoraAdapter& lora_adapter() { return g_pub; }

const LoraDenseDev* LoraAdapter::dense(int64_t layer, LoraTarget target) const {
    if (!is_loaded || layer < 0 || layer >= n_layers) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoraTarget::kCount) return nullptr;
    const LoraDeviceStore& st = current_store();
    if (!st.ready) return nullptr;
    const size_t idx = (size_t) layer * (size_t) LoraTarget::kCount + (size_t) ti;
    if (idx < st.dense.size() && st.dense[idx].valid()) return &st.dense[idx];
    return nullptr;
}

const LoraDenseDev* LoraAdapter::lm_head() const {
    if (!is_loaded || !has_lm_head_flag) return nullptr;
    const LoraDeviceStore& st = current_store();
    if (!st.ready || !st.lm_head.valid()) return nullptr;
    return &st.lm_head;
}

const LoraMoeDownDev* LoraAdapter::moe_down(int64_t layer) const {
    if (!is_loaded || layer < 0 || layer >= n_layers) return nullptr;
    const LoraDeviceStore& st = current_store();
    if (!st.ready) return nullptr;
    if ((size_t) layer < st.moe_down.size() && st.moe_down[(size_t) layer].valid()) return &st.moe_down[(size_t) layer];
    return nullptr;
}

void lora_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoraAdapter{};
    g_specs.clear();
    g_global_scale = 1.0f;
    g_host_moe_down.clear();
}

bool lora_adapter_load(const std::vector<LoraSpec>& specs, float global_scale, const LoraModelGeom& geom,
                       std::string& summary, std::string& err) {
    lora_adapter_free();
    if (specs.empty()) {
        summary = "none";
        return true;
    }

    strata::core::LoraHostBundle bundle;
    std::string loader_sum;
    if (!strata::core::lora_load_stack(specs, global_scale, geom, bundle, loader_sum, err)) return false;

    const int dev = current_dev();
    if (!upload_bundle_to_store(g_stores[dev], dev, bundle, err)) return false;

    LoraAdapter pub;
    pub.is_loaded = !bundle.empty();
    pub.n_layers = geom.n_layers;
    pub.n_embd = geom.n_embd;
    pub.total_dense_hooks = bundle.total_dense_hooks;
    pub.total_moe_down_layers = bundle.total_moe_down_layers;
    pub.max_dense_rank = bundle.max_dense_rank;
    pub.max_moe_down_rank = bundle.max_moe_down_rank;
    pub.has_lm_head_flag = bundle.lm_head.valid();
    pub.fingerprint = bundle.fingerprint;
    pub.vram_bytes = g_stores[dev].alloc_bytes;
    pub.adapters = bundle.adapters;

    pub.layer_dense_mask.assign((size_t) geom.n_layers, 0u);
    pub.layer_moe_down.assign((size_t) geom.n_layers, 0);
    g_host_moe_down.clear();
    if (bundle.total_moe_down_layers > 0) g_host_moe_down.resize((size_t) geom.n_layers);

    constexpr uint32_t kMixerInMask =
        (1u << (int) LoraTarget::kGdnQkv) | (1u << (int) LoraTarget::kGdnZ) | (1u << (int) LoraTarget::kGdnA) |
        (1u << (int) LoraTarget::kGdnB) | (1u << (int) LoraTarget::kQsaQ) | (1u << (int) LoraTarget::kQsaK) |
        (1u << (int) LoraTarget::kQsaV);

    for (int64_t l = 0; l < geom.n_layers; ++l) {
        uint32_t mask = 0u;
        for (int t = 0; t < (int) LoraTarget::kCount; ++t) {
            if (bundle.dense_at(l, (LoraTarget) t).valid()) mask |= (1u << t);
        }
        pub.layer_dense_mask[(size_t) l] = mask;
        if ((mask & kMixerInMask) != 0u) pub.has_any_mixer_in_flag = true;
        if (bundle.moe_down[(size_t) l].valid()) {
            pub.layer_moe_down[(size_t) l] = 1;
            const auto& m = bundle.moe_down[(size_t) l];
            auto& hm = g_host_moe_down[(size_t) l];
            hm.n_expert = m.n_expert;
            hm.n_ff = m.n_ff;
            hm.n_embd = m.n_embd;
            hm.rank = m.rank;
            hm.a_f16.resize(m.a.size());
            for (size_t i = 0; i < m.a.size(); ++i) hm.a_f16[i] = f16_from_f32(m.a[i]);
            hm.b_eff_f16_t.resize((size_t) m.n_expert * (size_t) m.rank * (size_t) m.n_embd);
            for (int e = 0; e < m.n_expert; ++e) {
                const float* se = m.b_eff.data() + (size_t) e * (size_t) m.n_embd * (size_t) m.rank;
                uint16_t* de = hm.b_eff_f16_t.data() + (size_t) e * (size_t) m.rank * (size_t) m.n_embd;
                for (int o = 0; o < m.n_embd; ++o) {
                    const float* row = se + (size_t) o * (size_t) m.rank;
                    for (int r = 0; r < m.rank; ++r) {
                        de[(size_t) r * (size_t) m.n_embd + (size_t) o] = f16_from_f32(row[r]);
                    }
                }
            }
        }
    }

    g_pub = std::move(pub);
    g_specs = specs;
    g_global_scale = global_scale;
    g_geom = geom;

    char buf[384];
    std::snprintf(buf, sizeof buf, "%s vram=%.1f MiB", loader_sum.c_str(),
                  (double) g_pub.vram_bytes / (1024.0 * 1024.0));
    summary = buf;
    return true;
}

bool lora_adapter_replicate(std::string& err) {
    if (!g_pub.loaded() || g_specs.empty()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    strata::core::LoraHostBundle bundle;
    std::string ignored_sum;
    if (!strata::core::lora_load_stack(g_specs, g_global_scale, g_geom, bundle, ignored_sum, err)) return false;
    return upload_bundle_to_store(g_stores[dev], dev, bundle, err);
}

void lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok, void* stream) {
    if (!g_pub.has_target(layer, target) || n_tok <= 0) return;
    run_dense<0>(g_pub.dense(layer, target), x, x_ld, y, y_ld, n_tok, dec_tmp_slot_of(target), stream);
}

void lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok,
                  void* stream) {
    if (!g_pub.has_target(layer, target) || n_tok <= 0) return;
    run_dense<1>(g_pub.dense(layer, target), x_f16, x_ld, y, y_ld, n_tok, dec_tmp_slot_of(target), stream);
}

void lora_add_bf16(const uint16_t* x_bf16, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok,
                   void* stream) {
    if (!g_pub.has_target(layer, target) || n_tok <= 0) return;
    run_dense<2>(g_pub.dense(layer, target), x_bf16, x_ld, y, y_ld, n_tok, dec_tmp_slot_of(target), stream);
}

void lora_add_pair(const float* x, int x_ld, float* y0, int y0_ld, LoraTarget t0, float* y1, int y1_ld, LoraTarget t1,
                   int64_t layer, int n_tok, void* stream) {
    if (!g_pub.loaded() || n_tok <= 0) return;
    const bool h0 = g_pub.has_target(layer, t0);
    const bool h1 = g_pub.has_target(layer, t1);
    if (!h0 && !h1) return;
    if (!h1) {
        run_dense<0>(g_pub.dense(layer, t0), x, x_ld, y0, y0_ld, n_tok, dec_tmp_slot_of(t0), stream);
        return;
    }
    if (!h0) {
        run_dense<0>(g_pub.dense(layer, t1), x, x_ld, y1, y1_ld, n_tok, dec_tmp_slot_of(t1), stream);
        return;
    }
    const LoraDenseDev* p0 = g_pub.dense(layer, t0);
    const LoraDenseDev* p1 = g_pub.dense(layer, t1);
    if (!p0 || !p0->valid() || !p1 || !p1->valid()) {
        if (p0 && p0->valid()) run_dense<0>(p0, x, x_ld, y0, y0_ld, n_tok, dec_tmp_slot_of(t0), stream);
        if (p1 && p1->valid()) run_dense<0>(p1, x, x_ld, y1, y1_ld, n_tok, dec_tmp_slot_of(t1), stream);
        return;
    }
    const int s0 = dec_tmp_slot_of(t0);
    const int s1 = dec_tmp_slot_of(t1);
    LoraDeviceStore& st = current_store();
    if (st.ready && s0 == s1 && n_tok <= kDecodeMaxTok && p0->in_dim == p1->in_dim && p0->out_dim <= kDecodeMaxOut &&
        p1->out_dim <= kDecodeMaxOut && p0->rank < 16 && p1->rank < 16 && is_vec_out(y0, p0->out_dim, y0_ld) &&
        is_vec_out(y1, p1->out_dim, y1_ld)) {
        const bool vec_in = is_vec_in<0>(x, p0->in_dim, x_ld);
        float* tmp0 = st.d_dec_tmp[s0];
        float* tmp1 = tmp0 + (size_t) kDecodeMaxTok * (size_t) st.max_rank;
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        const dim3 grid_a((unsigned) (p0->rank + p1->rank), (unsigned) n_tok);
        lora_dec_a_pair_kernel<<<grid_a, 256, 0, cs>>>(x, x_ld, p0->in_dim, p0->a, tmp0, p0->rank, p1->a, tmp1,
                                                       p1->rank, vec_in);
        const int nb0 = (p0->out_dim + 255) / 256;
        const int nb1 = (p1->out_dim + 255) / 256;
        const dim3 grid_b((unsigned) (nb0 + nb1), (unsigned) n_tok);
        lora_dec_b_pair_vec4_kernel<<<grid_b, 64, 0, cs>>>(tmp0, p0->b_eff, y0, y0_ld, p0->out_dim, p0->rank, nb0,
                                                           tmp1, p1->b_eff, y1, y1_ld, p1->out_dim, p1->rank);
        return;
    }
    run_dense<0>(p0, x, x_ld, y0, y0_ld, n_tok, s0, stream);
    run_dense<0>(p1, x, x_ld, y1, y1_ld, n_tok, s1, stream);
}

void lora_add_lm_head(const float* x, int x_ld, float* logits, int logits_ld, int n_tok, void* stream) {
    if (!g_pub.has_lm_head() || n_tok <= 0) return;
    run_dense<0>(g_pub.lm_head(), x, x_ld, logits, logits_ld, n_tok, 0, stream);
}

void lora_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    lora_gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void lora_gdn_ab_add_epilogue(const float* x, int x_ld, const float* alpha, const float* beta, const float* dt,
                              const float* ssm_a, float* gate_out, float* beta_out, int64_t layer, int hv, int n_tok,
                              void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const LoraDenseDev* pa = g_pub.has_target(layer, LoraTarget::kGdnA) ? g_pub.dense(layer, LoraTarget::kGdnA) : nullptr;
    const LoraDenseDev* pb = g_pub.has_target(layer, LoraTarget::kGdnB) ? g_pub.dense(layer, LoraTarget::kGdnB) : nullptr;
    if (!pa && !pb) {
        lora_gdn_ab_epilogue(alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok, stream);
        return;
    }
    const int in_dim = pa ? pa->in_dim : pb->in_dim;
    if (hv <= 256 && (!pa || (pa->in_dim == in_dim && pa->out_dim == hv)) &&
        (!pb || (pb->in_dim == in_dim && pb->out_dim == hv))) {
        const bool vec_in = is_vec_in<0>(x, in_dim, x_ld);
        lora_gdn_ab_add_epilogue_kernel<<<(unsigned) n_tok, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            x, x_ld, in_dim, alpha, beta, dt, ssm_a, gate_out, beta_out, hv, pa ? pa->a : nullptr,
            pa ? pa->b_eff : nullptr, pa ? pa->rank : 0, pb ? pb->a : nullptr, pb ? pb->b_eff : nullptr,
            pb ? pb->rank : 0, vec_in);
        return;
    }
    if (pa) run_dense<0>(pa, x, x_ld, const_cast<float*>(alpha), hv, n_tok, 0, stream);
    if (pb) run_dense<0>(pb, x, x_ld, const_cast<float*>(beta), hv, n_tok, 0, stream);
    lora_gdn_ab_epilogue(alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok, stream);
}

void lora_moe_down_add_q8_1(int64_t layer, const void* hq_q8_1, const int32_t* grp_start, const int32_t* n_groups,
                            const int32_t* ent_dst, const int32_t* ids, int cap_entries, float* out, void* stream) {
    if (!g_pub.has_moe_down(layer) || cap_entries <= 0) return;
    const LoraMoeDownDev* md = g_pub.moe_down(layer);
    if (!md || !md->valid()) return;
    const size_t smem = (size_t) (md->n_ff + md->rank) * sizeof(float);
    lora_moe_down_q8_1_kernel<<<(unsigned) cap_entries, 256, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const LoraQ81Block*>(hq_q8_1), grp_start, n_groups, ent_dst, ids, md->a_f16, md->b_eff_f16,
        md->n_expert, md->n_ff, md->n_embd, md->rank, out);
}

void lora_moe_down_add_single(int64_t layer, int32_t expert_id, const void* h, LoraMoeHFmt fmt, int n_rows, float* dm,
                              void* stream) {
    if (!g_pub.has_moe_down(layer) || n_rows <= 0) return;
    const LoraMoeDownDev* md = g_pub.moe_down(layer);
    if (!md || !md->valid() || expert_id < 0 || expert_id >= md->n_expert) return;
    const bool h_aligned = (fmt == LoraMoeHFmt::kF32)
                               ? ((reinterpret_cast<uintptr_t>(h) & 15u) == 0)
                               : ((fmt == LoraMoeHFmt::kF16) ? ((reinterpret_cast<uintptr_t>(h) & 7u) == 0) : true);
    const bool use_4row = (md->n_ff <= 1024) && ((md->n_ff & 3) == 0) && ((md->n_embd & 3) == 0) && h_aligned &&
                          ((reinterpret_cast<uintptr_t>(dm) & 15u) == 0);
    const int step = use_4row ? 4 : 1;
    const unsigned grid = (unsigned) std::min(std::max(1, (n_rows + step - 1) / step), 65535);
    const size_t smem = (size_t) step * (size_t) (md->n_ff + md->rank) * sizeof(float);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (fmt) {
        case LoraMoeHFmt::kF32:
            lora_moe_down_single_kernel<0><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm, use_4row);
            break;
        case LoraMoeHFmt::kF16:
            lora_moe_down_single_kernel<1><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm, use_4row);
            break;
        case LoraMoeHFmt::kActI8:
            lora_moe_down_single_kernel<2><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm, use_4row);
            break;
    }
}

void lora_moe_down_add_grouped(int64_t layer, const void* h, LoraMoeHFmt fmt, const int32_t* bounds, int n_groups,
                               int total_rows, int expert_offset, const LoraExpIdBatch& batch_ids, float* dm,
                               void* stream, bool dm_is_f16) {
    if (!g_pub.has_moe_down(layer) || n_groups <= 0 || total_rows <= 0) return;
    const LoraMoeDownDev* md = g_pub.moe_down(layer);
    if (!md || !md->valid()) return;
    const bool h_aligned = (fmt == LoraMoeHFmt::kF32)
                               ? ((reinterpret_cast<uintptr_t>(h) & 15u) == 0)
                               : ((fmt == LoraMoeHFmt::kF16) ? ((reinterpret_cast<uintptr_t>(h) & 7u) == 0) : true);
    const uintptr_t dm_mask = dm_is_f16 ? 7u : 15u;
    const bool use_4row = (md->n_ff <= 1024) && ((md->n_ff & 3) == 0) && ((md->n_embd & 3) == 0) && h_aligned &&
                          ((reinterpret_cast<uintptr_t>(dm) & dm_mask) == 0);
    const int step = use_4row ? 4 : 1;
    const unsigned grid = (unsigned) std::min(std::max(1, (total_rows + step - 1) / step), 65535);
    const size_t smem = (size_t) step * (size_t) (md->n_ff + md->rank) * sizeof(float);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto dispatch_fmt = [&](auto dm16_tag) {
        constexpr bool kDmF16 = decltype(dm16_tag)::value;
        switch (fmt) {
            case LoraMoeHFmt::kF32:
                lora_moe_down_grouped_kernel<0, kDmF16><<<grid, 256, smem, cs>>>(
                    h, bounds, n_groups, expert_offset, batch_ids, md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                    md->n_embd, md->rank, dm, use_4row);
                break;
            case LoraMoeHFmt::kF16:
                lora_moe_down_grouped_kernel<1, kDmF16><<<grid, 256, smem, cs>>>(
                    h, bounds, n_groups, expert_offset, batch_ids, md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                    md->n_embd, md->rank, dm, use_4row);
                break;
            case LoraMoeHFmt::kActI8:
                lora_moe_down_grouped_kernel<2, kDmF16><<<grid, 256, smem, cs>>>(
                    h, bounds, n_groups, expert_offset, batch_ids, md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                    md->n_embd, md->rank, dm, use_4row);
                break;
        }
    };
    if (dm_is_f16) dispatch_fmt(std::true_type{});
    else dispatch_fmt(std::false_type{});
}

void lora_moe_down_add_host(int64_t layer, int32_t expert_id, const float* h, float* out) {
    if (!g_pub.has_moe_down(layer) || layer < 0 || (size_t) layer >= g_host_moe_down.size()) return;
    const auto& hm = g_host_moe_down[(size_t) layer];
    if (!hm.valid() || expert_id < 0 || expert_id >= hm.n_expert || !h || !out) return;
    const int r = hm.rank;
    const int n_ff = hm.n_ff;
    const int n_embd = hm.n_embd;
    std::vector<float> tmp((size_t) r, 0.0f);
    const uint16_t* ae = hm.a_f16.data() + (size_t) expert_id * (size_t) r * (size_t) n_ff;
    for (int ri = 0; ri < r; ++ri) {
        const uint16_t* ar = ae + (size_t) ri * (size_t) n_ff;
        float acc = 0.0f;
        for (int k = 0; k < n_ff; ++k) acc += h[k] * f32_from_f16(ar[k]);
        tmp[(size_t) ri] = acc;
    }
    const uint16_t* be = hm.b_eff_f16_t.data() + (size_t) expert_id * (size_t) r * (size_t) n_embd;
    for (int ri = 0; ri < r; ++ri) {
        const float tr = tmp[(size_t) ri];
        const uint16_t* br = be + (size_t) ri * (size_t) n_embd;
        for (int o = 0; o < n_embd; ++o) out[o] += tr * f32_from_f16(br[o]);
    }
}

}  // namespace strata::kernels
