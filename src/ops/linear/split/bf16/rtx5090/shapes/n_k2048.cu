#include "ops/linear/split/dispatch.h"
#include "ops/linear/split/bf16/launch.cuh"

#include <utility>

namespace ninfer::ops::detail::linear_split {
namespace {
using Gemv = Bf16ScheduleInstance<
    Bf16A16GemvSchedule<2, 1, 1, 16, 4, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                        Bf16PhaseOrder::Sequential, 1, 1, 4, 2>, 2048>;
using Mma = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<32, 32, 64, 16, 8, 3, 1, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>, 2048>;

template <int... Rows>
void launch_split(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                  cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<Rows...>;
    const auto output = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return Output{{static_cast<__nv_bfloat16*>(out[I].data)...}};
    }(std::make_index_sequence<sizeof...(Rows)>{});
    const Bf16SplitRoutes<Output> routes{bf16_a16_operands(x, weights.first), output, stream};
    if (x.ne[1] == 1) routes.template gemv<Gemv>();
    else routes.template mma<Mma>();
}
} // namespace

const SplitShape kBf16SplitN8192K2048{8192, 2048, kSplitRows<4096, 4096>, launch_split<4096, 4096>};
const SplitShape kBf16SplitN1664K2048{1664, 2048, kSplitRows<512, 512, 512, 128>,
                                     launch_split<512, 512, 512, 128>};
const SplitShape kBf16SplitN9856K2048{9856, 2048, kSplitRows<512, 512, 128, 4096, 4096, 512>,
                                     launch_split<512, 512, 128, 4096, 4096, 512>};
const SplitShape kBf16SplitN1152K2048{1152, 2048, kSplitRows<512, 512, 128>,
                                     launch_split<512, 512, 128>};
const SplitShape kBf16SplitN12288K2048{12288, 2048, kSplitRows<8192, 4096>,
                                      launch_split<8192, 4096>};
} // namespace ninfer::ops::detail::linear_split
