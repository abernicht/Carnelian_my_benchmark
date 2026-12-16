// src/kernels/lora_adapter_stub.cpp - Host/fallback stubs for backends without CUDA/HIP LoRA kernels.
#include "strata/kernels/lora_adapter.hpp"

namespace strata::kernels {
namespace {
LoraAdapter g_empty;
}

const LoraAdapter& lora_adapter() { return g_empty; }
const LoraDenseDev* LoraAdapter::dense(int64_t, LoraTarget) const { return nullptr; }
const LoraDenseDev* LoraAdapter::lm_head() const { return nullptr; }
const LoraMoeDownDev* LoraAdapter::moe_down(int64_t) const { return nullptr; }

bool lora_adapter_load(const std::vector<LoraSpec>& specs, float, const LoraModelGeom&, std::string& summary,
                       std::string& err) {
    if (specs.empty()) {
        summary = "none";
        return true;
    }
    err = "lora_adapter: --lora is only built on CUDA/HIP GPU backends";
    return false;
}

bool lora_adapter_replicate(std::string&) { return true; }
void lora_adapter_free() {}

void lora_add(const float*, int, float*, int, int64_t, LoraTarget, int, void*) {}
void lora_add_f16(const uint16_t*, int, float*, int, int64_t, LoraTarget, int, void*) {}
void lora_add_bf16(const uint16_t*, int, float*, int, int64_t, LoraTarget, int, void*) {}
void lora_add_pair(const float*, int, float*, int, LoraTarget, float*, int, LoraTarget, int64_t, int, void*) {}
void lora_add_lm_head(const float*, int, float*, int, int, void*) {}
void lora_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {}
void lora_gdn_ab_add_epilogue(const float*, int, const float*, const float*, const float*, const float*, float*, float*,
                              int64_t, int, int, void*) {}
void lora_moe_down_add_q8_1(int64_t, const void*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int,
                            float*, void*) {}
void lora_moe_down_add_single(int64_t, int32_t, const void*, LoraMoeHFmt, int, float*, void*) {}
void lora_moe_down_add_grouped(int64_t, const void*, LoraMoeHFmt, const int32_t*, int, int, int, const LoraExpIdBatch&,
                               float*, void*, bool) {}
void lora_moe_down_add_host(int64_t, int32_t, const float*, float*) {}

}  // namespace strata::kernels
