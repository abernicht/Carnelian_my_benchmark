// src/kernels/cuda/lora_adapter.cu - Stackable PEFT / GGUF LoRA runtime & CUDA/HIP kernels.
#include "strata/kernels/lora_adapter.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxDevices = 16;
#if defined(__HIPCC__)
// Keep decode verify windows (up to n <= 16) on zero-alloc custom kernels so hipStreamBeginCapture never triggers
// lazy hipBLAS/Tensile loading.
constexpr int kCublasMinTok = 17;
#else
constexpr int kCublasMinTok = 8;
#endif

struct LoraQ81Block {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t qs[32];
};
static_assert(sizeof(LoraQ81Block) == 36);

struct LoraDeviceStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    size_t alloc_bytes = 0;

    // Dense per-layer pairs: [layer * kCount + target]
    std::vector<LoraDenseDev> dense;
    // Per-layer 3D routed-expert down_proj: [layer]
    std::vector<LoraMoeDownDev> moe_down;
    // Global lm_head
    LoraDenseDev lm_head;

    // Fixed scratch buffers (zero token-path allocs, CUDA/HIP-graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, max_dense_rank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, max_dense_rank] (dedicated for shared-expert side stream)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    int max_rank = 0;
    int max_f16_in_dim = 0;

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

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        alloc_bytes = 0;
        dense.clear();
        moe_down.clear();
        lm_head = LoraDenseDev{};
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_rank = 0;
        max_f16_in_dim = 0;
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
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_eff_f16;
    bool valid() const { return rank > 0 && !a_f16.empty() && !b_eff_f16.empty(); }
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

// ================================ CUDA / HIP KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
#if defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) v += __shfl_down(v, off);
    return __shfl(v, 0);
#else
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#endif
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int warp = tid / warpSize;
    const int nwarps = blockDim.x / warpSize;
    v = warp_sum_f(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < nwarps) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// Project A (FP32 input): tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const float tot = block_sum_256(sum, smem);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

// Project A (FP16 input): tmp[t, r] = sum_k f32(x_f16[t, k]) * A[r, k]
__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = f32_from_f16(xr[k]);
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const float tot = block_sum_256(sum, smem);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS/hipBLAS prefill LoRA path
__global__ void lora_f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                            int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = f32_from_f16(src[(size_t) r * (size_t) src_ld + (size_t) c]);
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void lora_gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                            const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                            float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                            int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// ---------------- 3D Routed-Expert down_proj LoRA Kernels (Fused, Zero Scratch) ----------------

// Shared device routine: given s_h[0..n_ff-1] already populated in dynamic shared memory,
// compute tmp[0..rank-1] = A[e] @ s_h and accumulate out_row[o] += sum_r B_eff[e, o, r] * tmp[r].
__device__ __forceinline__ void moe_down_apply_row(int e, const uint16_t* __restrict__ a_f16,
                                                   const uint16_t* __restrict__ b_eff_f16, int n_ff, int n_embd,
                                                   int rank, float* s_h, float* s_tmp, float* s_red,
                                                   float* __restrict__ out_row) {
    const int tid = threadIdx.x;
    const uint16_t* ae = a_f16 + (size_t) e * (size_t) rank * (size_t) n_ff;
    for (int r = 0; r < rank; ++r) {
        const uint16_t* ar = ae + (size_t) r * (size_t) n_ff;
        float sum = 0.0f;
        for (int k = tid; k < n_ff; k += blockDim.x) sum += s_h[k] * f32_from_f16(ar[k]);
        const float tot = block_sum_256(sum, s_red);
        if (tid == 0) s_tmp[r] = tot;
        __syncthreads();
    }
    const uint16_t* be = b_eff_f16 + (size_t) e * (size_t) n_embd * (size_t) rank;
    for (int o = tid; o < n_embd; o += blockDim.x) {
        const uint16_t* br = be + (size_t) o * (size_t) rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc += s_tmp[r] * f32_from_f16(br[r]);
        out_row[o] += acc;
    }
}

// Decode kernel: reads Q8_1 hq[i] for grouped entry i in [grp_start[0], grp_start[n_groups[0]]).
// Launch: grid(cap_entries), block(256), smem((n_ff + rank) * sizeof(float))
__global__ void lora_moe_down_q8_1_kernel(const LoraQ81Block* __restrict__ hq, const int32_t* __restrict__ grp_start,
                                          const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                          const int32_t* __restrict__ ids, const uint16_t* __restrict__ a_f16,
                                          const uint16_t* __restrict__ b_eff_f16, int n_expert, int n_ff, int n_embd,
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
    __shared__ float s_red[8];

    const int tid = threadIdx.x;
    const int nb = n_ff >> 5;
    const LoraQ81Block* row_blk = hq + (size_t) i * (size_t) nb;
    for (int k = tid; k < n_ff; k += blockDim.x) {
        const int b = k >> 5;
        const int j = k & 31;
        const float d = f32_from_f16(row_blk[b].d_f16);
        s_h[k] = d * (float) row_blk[b].qs[j];
    }
    __syncthreads();
    moe_down_apply_row(e, a_f16, b_eff_f16, n_ff, n_embd, rank, s_h, s_tmp, s_red,
                       out + (size_t) dst * (size_t) n_embd);
}

template <int Fmt>
__device__ __forceinline__ void load_prefill_h_row(const void* h_base, int row, int n_ff, float* s_h) {
    const int tid = threadIdx.x;
    if constexpr (Fmt == 0) {
        const float* hr = static_cast<const float*>(h_base) + (size_t) row * (size_t) n_ff;
        for (int k = tid; k < n_ff; k += blockDim.x) s_h[k] = hr[k];
    } else if constexpr (Fmt == 1) {
        const uint16_t* hr = static_cast<const uint16_t*>(h_base) + (size_t) row * (size_t) n_ff;
        for (int k = tid; k < n_ff; k += blockDim.x) s_h[k] = f32_from_f16(hr[k]);
    } else {
        // ActI8: 80 bytes per 64 values: int8 codes[64], float d0, float d1, float s0, float s1
        constexpr int kAB = 80;
        const int row_bytes = (n_ff >> 6) * kAB;
        const uint8_t* hr = static_cast<const uint8_t*>(h_base) + (size_t) row * (size_t) row_bytes;
        for (int k = tid; k < n_ff; k += blockDim.x) {
            const int blk64 = k >> 6;
            const int j = k & 63;
            const uint8_t* bp = hr + blk64 * kAB;
            const int8_t q = static_cast<int8_t>(bp[j]);
            float d = 0.0f;
            const uint8_t* dp = bp + ((j < 32) ? 64 : 68);
            __builtin_memcpy(&d, dp, 4);
            s_h[k] = d * (float) q;
        }
    }
}

// Prefill single-expert kernel: applies expert `expert_id` to rows [0, n_rows).
template <int Fmt>
__global__ void lora_moe_down_single_kernel(const void* __restrict__ h, int expert_id, int n_rows,
                                            const uint16_t* __restrict__ a_f16, const uint16_t* __restrict__ b_eff_f16,
                                            int n_ff, int n_embd, int rank, float* __restrict__ dm) {
    extern __shared__ float smem_dyn[];
    float* s_h = smem_dyn;
    float* s_tmp = smem_dyn + n_ff;
    __shared__ float s_red[8];

    for (int r = (int) blockIdx.x; r < n_rows; r += (int) gridDim.x) {
        load_prefill_h_row<Fmt>(h, r, n_ff, s_h);
        __syncthreads();
        moe_down_apply_row(expert_id, a_f16, b_eff_f16, n_ff, n_embd, rank, s_h, s_tmp, s_red,
                           dm + (size_t) r * (size_t) n_embd);
        __syncthreads();
    }
}

// Prefill grouped kernel: `bounds[0..n_groups]` partitions rows in [bounds[0], bounds[n_groups]).
// `batch_ids.count > 0` maps group g -> batch_ids.ids[g]; otherwise expert = expert_offset + g.
template <int Fmt>
__global__ void lora_moe_down_grouped_kernel(const void* __restrict__ h, const int32_t* __restrict__ bounds,
                                             int n_groups, int expert_offset, LoraExpIdBatch batch_ids,
                                             const uint16_t* __restrict__ a_f16, const uint16_t* __restrict__ b_eff_f16,
                                             int n_expert, int n_ff, int n_embd, int rank, float* __restrict__ dm) {
    if (n_groups <= 0) return;
    const int r_lo = bounds[0];
    const int r_hi = bounds[n_groups];
    const int n_rows = r_hi - r_lo;
    if (n_rows <= 0) return;

    extern __shared__ float smem_dyn[];
    float* s_h = smem_dyn;
    float* s_tmp = smem_dyn + n_ff;
    __shared__ float s_red[8];

    for (int idx = (int) blockIdx.x; idx < n_rows; idx += (int) gridDim.x) {
        const int r = r_lo + idx;
        // Binary search bounds[0..n_groups] to find group g with bounds[g] <= r < bounds[g+1].
        int lo = 0, hi = n_groups;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid;
            else hi = mid;
        }
        const int e = (batch_ids.count > 0) ? batch_ids.ids[lo] : (expert_offset + lo);
        if (e < 0 || e >= n_expert) continue;
        load_prefill_h_row<Fmt>(h, r, n_ff, s_h);
        __syncthreads();
        moe_down_apply_row(e, a_f16, b_eff_f16, n_ff, n_embd, rank, s_h, s_tmp, s_red,
                           dm + (size_t) r * (size_t) n_embd);
        __syncthreads();
    }
}

// ================================ Upload & Dispatch Helpers ================================

bool upload_bundle_to_store(LoraDeviceStore& st, int dev, const strata::core::LoraHostBundle& bundle, std::string& err) {
    st.reset();
    st.device = dev;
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
        dst.b_eff = st.upload_f32(src.b_eff, err);
        if (!dst.b_eff) { st.reset(); return false; }
        dst.in_dim = src.in_dim;
        dst.out_dim = src.out_dim;
        dst.rank = src.rank;
    }

    if (bundle.lm_head.valid()) {
        st.lm_head.a = st.upload_f32(bundle.lm_head.a, err);
        if (!st.lm_head.a) { st.reset(); return false; }
        st.lm_head.b_eff = st.upload_f32(bundle.lm_head.b_eff, err);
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
        dst.b_eff_f16 = st.upload_f16_from_f32(src.b_eff, err);
        if (!dst.b_eff_f16) { st.reset(); return false; }
        dst.n_expert = src.n_expert;
        dst.n_ff = src.n_ff;
        dst.n_embd = src.n_embd;
        dst.rank = src.rank;
    }

    // Dynamic fixed scratch buffers sized to the actual stacked rank (no hardcoded 128 cap).
    st.max_rank = std::max(1, bundle.max_dense_rank);
    st.max_f16_in_dim = std::max(1, bundle.max_in_dim);
    if (bundle.total_dense_hooks > 0 || bundle.lm_head.valid()) {
        st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) st.max_rank * sizeof(float), err));
        st.d_sh_lora_tmp =
            static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) st.max_rank * sizeof(float), err));
        st.d_f16_tmp =
            static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) st.max_f16_in_dim * sizeof(float), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp) {
            st.reset();
            return false;
        }
        if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
            st.blas = nullptr;  // graceful fallback to custom kernels
        }
    }

    st.ready = true;
    return true;
}

void run_dense_f32(const LoraDenseDev* lp, const float* x, int x_ld, float* y, int y_ld, int n_tok, bool is_sh,
                   void* stream) {
    if (!lp || !lp->valid() || n_tok <= 0) return;
    LoraDeviceStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void run_dense_f16(const LoraDenseDev* lp, const uint16_t* x_f16, int x_ld, float* y, int y_ld, int n_tok, bool is_sh,
                   void* stream) {
    if (!lp || !lp->valid() || n_tok <= 0) return;
    LoraDeviceStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            lora_f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                          lp->in_dim, nt);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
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

    // Populate fast host metadata & per-layer bitmasks.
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
            hm.b_eff_f16.resize(m.b_eff.size());
            for (size_t i = 0; i < m.b_eff.size(); ++i) hm.b_eff_f16[i] = f16_from_f32(m.b_eff[i]);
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
    const bool is_sh = (target == LoraTarget::kShGate || target == LoraTarget::kShUp || target == LoraTarget::kShDown);
    run_dense_f32(g_pub.dense(layer, target), x, x_ld, y, y_ld, n_tok, is_sh, stream);
}

void lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, LoraTarget target, int n_tok,
                  void* stream) {
    if (!g_pub.has_target(layer, target) || n_tok <= 0) return;
    const bool is_sh = (target == LoraTarget::kShGate || target == LoraTarget::kShUp || target == LoraTarget::kShDown);
    run_dense_f16(g_pub.dense(layer, target), x_f16, x_ld, y, y_ld, n_tok, is_sh, stream);
}

void lora_add_lm_head(const float* x, int x_ld, float* logits, int logits_ld, int n_tok, void* stream) {
    if (!g_pub.has_lm_head() || n_tok <= 0) return;
    run_dense_f32(g_pub.lm_head(), x, x_ld, logits, logits_ld, n_tok, /*is_sh=*/false, stream);
}

void lora_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    lora_gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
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
    const unsigned grid = (unsigned) std::min(n_rows, 65535);
    const size_t smem = (size_t) (md->n_ff + md->rank) * sizeof(float);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (fmt) {
        case LoraMoeHFmt::kF32:
            lora_moe_down_single_kernel<0><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm);
            break;
        case LoraMoeHFmt::kF16:
            lora_moe_down_single_kernel<1><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm);
            break;
        case LoraMoeHFmt::kActI8:
            lora_moe_down_single_kernel<2><<<grid, 256, smem, cs>>>(h, expert_id, n_rows, md->a_f16, md->b_eff_f16,
                                                                    md->n_ff, md->n_embd, md->rank, dm);
            break;
    }
}

void lora_moe_down_add_grouped(int64_t layer, const void* h, LoraMoeHFmt fmt, const int32_t* bounds, int n_groups,
                               int total_rows, int expert_offset, const LoraExpIdBatch& batch_ids, float* dm,
                               void* stream) {
    if (!g_pub.has_moe_down(layer) || n_groups <= 0 || total_rows <= 0) return;
    const LoraMoeDownDev* md = g_pub.moe_down(layer);
    if (!md || !md->valid()) return;
    const unsigned grid = (unsigned) std::min(total_rows, 65535);
    const size_t smem = (size_t) (md->n_ff + md->rank) * sizeof(float);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (fmt) {
        case LoraMoeHFmt::kF32:
            lora_moe_down_grouped_kernel<0><<<grid, 256, smem, cs>>>(h, bounds, n_groups, expert_offset, batch_ids,
                                                                     md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                                                                     md->n_embd, md->rank, dm);
            break;
        case LoraMoeHFmt::kF16:
            lora_moe_down_grouped_kernel<1><<<grid, 256, smem, cs>>>(h, bounds, n_groups, expert_offset, batch_ids,
                                                                     md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                                                                     md->n_embd, md->rank, dm);
            break;
        case LoraMoeHFmt::kActI8:
            lora_moe_down_grouped_kernel<2><<<grid, 256, smem, cs>>>(h, bounds, n_groups, expert_offset, batch_ids,
                                                                     md->a_f16, md->b_eff_f16, md->n_expert, md->n_ff,
                                                                     md->n_embd, md->rank, dm);
            break;
    }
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
    const uint16_t* be = hm.b_eff_f16.data() + (size_t) expert_id * (size_t) n_embd * (size_t) r;
    for (int o = 0; o < n_embd; ++o) {
        const uint16_t* br = be + (size_t) o * (size_t) r;
        float acc = 0.0f;
        for (int ri = 0; ri < r; ++ri) acc += tmp[(size_t) ri] * f32_from_f16(br[ri]);
        out[o] += acc;
    }
}

}  // namespace strata::kernels
