#pragma once

#include <torch/torch.h>

#include <deep_gemm/experimental/aiv_bw_probe.hpp>
#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::experimental {

static void aiv_bw_probe(const torch::Tensor& src, const uint32_t mode, const uint32_t num_iters) {
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);
    DJ_HOST_ASSERT(src.scalar_type() == at::kByte and src.is_contiguous());
    DJ_HOST_ASSERT(mode <= 2);
    const uint32_t bytes_per_core = src.numel() / kNumAICores;
    DJ_HOST_ASSERT(bytes_per_core % (3 * 128 * 1024) == 0);

    const auto code = std::format(R"(
#include <deep_gemm/experimental/aiv_bw_probe.hpp>

using namespace deep_gemm::experimental;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&aiv_bw_probe_kernel);
}}
)");
    const auto kernel = jit->compile("aiv_bw_probe", code);
    launch_replicated(kernel, {.num_blocks = kNumAICores}, BwProbeArgs{
        .src = reinterpret_cast<uint8_t*>(src.data_ptr()), .bytes_per_core = bytes_per_core,
        .num_iters = num_iters, .mode = mode});
}

} // namespace deep_gemm::experimental
