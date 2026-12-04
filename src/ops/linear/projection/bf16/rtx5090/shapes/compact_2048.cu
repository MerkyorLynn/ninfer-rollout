#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Gemv = Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct,
                                Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 1, 4, 2>;
using Mma = Bf16A16MmaSchedule<32, 32, 64, 16, 8, 3, 1, Cache::cg, Cache::cg,
                              Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;
} // namespace

Bf16Launch select_bf16_compact_2048(std::int32_t tokens) {
    return tokens == 1 ? launch_bf16_gemv<Gemv> : launch_bf16_mma<Mma>;
}
} // namespace ninfer::ops::detail
