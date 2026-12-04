#pragma once

#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_complete::fp8_f32 {
using Shape = moe_cuda::SwiGLUH2048I512E256K8;

template <class Arena>
Tensor allocate_activation(Arena& arena, int tokens) {
    return arena.alloc(DType::FP32, {Shape::intermediate, Shape::top_k + 1, tokens});
}

void launch(const Tensor& input, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
            ExpertSubset subset, const ScaledSwiGLUTerm& shared, MoeEpilogue mode, Tensor& output,
            const Tensor& activation, moe_cuda::TokenValidity valid, CudaExecutionView execution);
} // namespace ninfer::ops::detail::moe_complete::fp8_f32
