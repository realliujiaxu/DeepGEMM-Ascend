#pragma once

#include <torch/torch.h>

#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>
#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::experimental {

static void launch_v41f_wv_o_proj(const torch::Tensor& x, const torch::Tensor& wv_weight,
                                  const std::pair<torch::Tensor, torch::Tensor>& o_weight, const torch::Tensor& y,
                                  const torch::Tensor& x_sf = {}, const torch::Tensor& wv_sf = {}) {
    // Validate device placement and problem dimensions
    constexpr uint32_t kWvInputDim = 4096, kWvOutputDim = 1024;
    constexpr uint32_t kInputSFK = kWvInputDim / MX_SF_DIVISOR;
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);
    const bool bf16_wv = !x_sf.defined();
    const auto wv_dtype = bf16_wv ? at::kBFloat16 : at::kFloat8_e4m3fn;
    DJ_HOST_ASSERT(x.dim() == 3 and x.size(0) > 0);
    const int64_t m = x.size(0), num_groups = x.size(1);
    DJ_HOST_ASSERT(num_groups == 8 or num_groups == 16);
    const int64_t hidden = num_groups == 16 ? 7168 : 5120;
    const int64_t mid_dim = num_groups * kWvOutputDim, mid_sf_k = mid_dim / MX_SF_DIVISOR;
    for (const auto& t: {wv_weight, o_weight.first, o_weight.second, y})
        DJ_HOST_ASSERT(t.device() == x.device());

    DJ_HOST_ASSERT(x.scalar_type() == wv_dtype and x.is_contiguous());
    DJ_HOST_ASSERT(wv_weight.scalar_type() == wv_dtype and wv_weight.is_contiguous());
    DJ_HOST_ASSERT(x.sizes() == at::IntArrayRef({m, num_groups, kWvInputDim}));
    DJ_HOST_ASSERT(wv_weight.sizes() == at::IntArrayRef({num_groups, kWvOutputDim, kWvInputDim}));
    if (!bf16_wv) {
        for (const auto& sf: {x_sf, wv_sf})
            DJ_HOST_ASSERT(sf.device() == x.device() and sf.scalar_type() == at::kShort);
        DJ_HOST_ASSERT(x_sf.sizes() == at::IntArrayRef({m, num_groups, kInputSFK}) and x_sf.stride(2) >= m and
                       x_sf.stride(1) == kInputSFK * x_sf.stride(2) and (m == 1 or x_sf.stride(0) == 1));
        DJ_HOST_ASSERT(wv_sf.sizes() == at::IntArrayRef({num_groups, kWvOutputDim, kInputSFK}) and
                       wv_sf.strides() == at::IntArrayRef({kInputSFK * kWvOutputDim, 1, kWvOutputDim}));
    }
    DJ_HOST_ASSERT(o_weight.first.scalar_type() == at::kFloat8_e4m3fn and o_weight.first.is_contiguous());
    DJ_HOST_ASSERT(o_weight.second.scalar_type() == at::kShort);
    DJ_HOST_ASSERT(y.scalar_type() == at::kBFloat16 and y.is_contiguous());
    DJ_HOST_ASSERT(o_weight.first.sizes() == at::IntArrayRef({hidden, mid_dim}));
    DJ_HOST_ASSERT(o_weight.second.sizes() == at::IntArrayRef({hidden, mid_sf_k}) and
                   o_weight.second.strides() == at::IntArrayRef({1, hidden}));
    DJ_HOST_ASSERT(y.sizes() == at::IntArrayRef({m, hidden}));
    DJ_HOST_ASSERT(reinterpret_cast<uintptr_t>(y.data_ptr()) % 32 == 0);

    // Instantiate, compile and launch the fused kernel
    const uint32_t block_m = std::min<int64_t>(aligned(m, FRAC_MN), 256);
    const auto code = std::format(R"(
#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>

using namespace deep_gemm::experimental;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&v41f_wv_o_proj_kernel<{}, {}, {}, {}>);
}}
)", block_m, m <= block_m, bf16_wv ? "bfloat16_t" : "float8_e4m3_t", num_groups);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("v41f_wv_o_proj", code);
        return;
    }
    const auto kernel = jit->compile("v41f_wv_o_proj", code);
    const auto mid = torch::empty({m, num_groups, kWvOutputDim}, o_weight.first.options());
    const auto mid_sf = torch::empty({aligned(m, FRAC_MN), mid_sf_k}, o_weight.second.options());
    launch_replicated(kernel, {.num_blocks = kNumAICores}, WvOProjArgs{
        .x = x.data_ptr(), .x_sf = bf16_wv ? nullptr : x_sf.data_ptr(),
        .wv = wv_weight.data_ptr(), .wv_sf = bf16_wv ? nullptr : wv_sf.data_ptr(),
        .o = o_weight.first.data_ptr(), .mid = mid.data_ptr(), .mid_sf = mid_sf.data_ptr(),
        .shape_m = uint32_t(m), .x_sf_stride = bf16_wv ? 0u : uint32_t(x_sf.stride(2)),
        .o_sf = o_weight.second.data_ptr(), .y = y.data_ptr()});
}

static void v41f_wv_o_proj(const std::pair<torch::Tensor, torch::Tensor>& x,
                           const std::pair<torch::Tensor, torch::Tensor>& wv_weight,
                           const std::pair<torch::Tensor, torch::Tensor>& o_weight, const torch::Tensor& y) {
    launch_v41f_wv_o_proj(x.first, wv_weight.first, o_weight, y, x.second, wv_weight.second);
}

static void v41f_wv_o_proj_bf16(const torch::Tensor& x, const torch::Tensor& wv_weight,
                                const std::pair<torch::Tensor, torch::Tensor>& o_weight, const torch::Tensor& y) {
    launch_v41f_wv_o_proj(x, wv_weight, o_weight, y);
}

} // namespace deep_gemm::experimental
