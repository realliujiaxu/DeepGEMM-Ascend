#pragma once

#include <deep_gemm/common.hpp>

namespace deep_gemm::experimental {

// Pure streaming-bandwidth probe: no math, no epilogue. Every launch moves
// num_iters * kNumAICores * bytes_per_core bytes in every mode, so achieved
// bandwidth is directly comparable across modes:
//   mode 0: the per-core slice is loaded entirely by AIC MTE2 (GM -> L1, hardware ND -> NZ)
//   mode 1: the per-core slice is split evenly across the two AIVs (GM -> UB -> L1)
//   mode 2: AIC MTE2 takes one third, each AIV takes one third (the v41f_wv_o_proj pattern)
struct BwProbeArgs {
    DG_GM_PTR(uint8_t) src;
    uint32_t bytes_per_core;
    uint32_t num_iters;
    uint32_t mode;
};

} // namespace deep_gemm::experimental

#ifdef DG_DEVICE_CODE
#include <deep_gemm/ascend.hpp>

namespace deep_gemm::experimental {

inline constexpr uint32_t kProbeRows = 128, kProbeCols = 1024;  // 128KB tiles
inline constexpr uint32_t kProbeTileBytes = kProbeRows * kProbeCols;

__global__ __mix__(1, 2) void aiv_bw_probe_kernel(BwProbeArgs) {
    asc_init();
    const auto& [src, bytes_per_core, num_iters, mode] = get_replicated_args<BwProbeArgs>();

    constexpr auto kL2Ctrl = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    // AIC and AIVs write disjoint L1 regions: [0, 128KB) vs [256KB, 384KB)
    constexpr l1_ptr<uint8_t, Major::K> l1_aic(kProbeRows, kProbeCols, 0);
    constexpr l1_ptr<uint8_t, Major::K> l1_aiv(kProbeRows, kProbeCols, 2 * kProbeTileBytes);
    constexpr ub_ptr<uint8_t> ub_stage(kProbeRows, kProbeCols, 0);

    if ASCEND_IS_AIC {
        const uint32_t my_bytes = mode == 0 ? bytes_per_core : (mode == 2 ? bytes_per_core / 3 : 0);
        const uint32_t num_tiles = my_bytes / kProbeTileBytes;
        const gm_ptr<uint8_t, Major::K> gm_slice(kProbeCols, reinterpret_cast<uintptr_t>(src + uint64_t(block_idx) * bytes_per_core), kProbeCols);
        // MTE2 is an in-order queue; back-to-back DMA into the same L1 slot serializes on the engine
        for (uint32_t iter_idx = 0; iter_idx < num_iters; ++ iter_idx)
            for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++ tile_idx)
                copy_gm_to_l1(l1_aic, gm_slice.index(tile_idx * kProbeRows, 0), kProbeRows, kProbeCols, kL2Ctrl);
    } else {
        const uint32_t subblock_idx = asc_get_sub_block_id();
        const uint32_t aiv_bytes = mode == 1 ? bytes_per_core / 2 : (mode == 2 ? bytes_per_core / 3 : 0);
        const uint32_t num_tiles = aiv_bytes / kProbeTileBytes;
        // mode 1: halves [0, B/2) / [B/2, B); mode 2: thirds 1 and 2 (AIC takes third 0)
        const uint32_t start_bytes = mode == 1 ? subblock_idx * aiv_bytes : bytes_per_core / 3 + subblock_idx * aiv_bytes;
        __gm__ uint8_t* gm_base = src + uint64_t(block_idx) * bytes_per_core + start_bytes;

        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kUBFull{0};
        constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kUBEmpty{0};
        notify<PIPE_MTE3, PIPE_MTE2, 2>(kUBEmpty);
        for (uint32_t iter_idx = 0; iter_idx < num_iters; ++ iter_idx)
            for (uint32_t tile_idx = 0; tile_idx < num_tiles; ++ tile_idx) {
                const uint32_t stage_idx = tile_idx % 2;
                wait<PIPE_MTE3, PIPE_MTE2>(kUBEmpty, stage_idx);
                copy_gm_to_ub(ub_stage[stage_idx], gm_base + (uint64_t(iter_idx) * num_tiles + tile_idx) * kProbeTileBytes,
                              kProbeCols, kL2Ctrl);
                notify<PIPE_MTE2, PIPE_MTE3>(kUBFull, stage_idx);

                wait<PIPE_MTE2, PIPE_MTE3>(kUBFull, stage_idx);
                asc_copy_ub2l1(l1_aiv.ptr<uint8_t>(), ub_stage[stage_idx].ptr<uint8_t>(), kProbeRows, kProbeCols, 0, 0);
                notify<PIPE_MTE3, PIPE_MTE2>(kUBEmpty, stage_idx);
            }
    }
}

} // namespace deep_gemm::experimental
#endif
