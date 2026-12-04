#include "ops/moe/topk_softmax_swiglu_moe/fp8/rtx5090/shapes/h2048_i512_e256_k8/launch.h"
#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/topk_softmax_route/dispatch.h"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_fp8_f32(int columns, int, ExpertSubsetKind) {
    Plan plan;
    plan.implementation = kernel::ExpertImplementation::Fp8BlockF32;
    plan.router = moe_route::select_h2048_e256_k8(columns);
    return plan;
}
} // namespace
const ShapePolicy& fp8_f32_h2048_i512_e256_k8() {
    static const ShapePolicy policy{select_fp8_f32, moe_route::allocation_boundaries()};
    return policy;
}

namespace fp8_f32 {
namespace {
constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
constexpr int Routes = K + 1, Warp = 32;

struct Matrix {
    const std::uint8_t* codes;
    const float* scales;
};

__device__ Matrix expert_matrix(const ExpertMatrixDeviceView& bank, int id) {
    const auto index = bank.expert_indices ? bank.expert_indices[id] : std::uint32_t(id);
    const std::uint64_t code = bank.offsets ? bank.offsets[id] : index * bank.code_stride;
    const std::uint64_t scale = bank.offsets ? bank.offsets[id] : index * bank.scale_stride;
    return {reinterpret_cast<const std::uint8_t*>(bank.codes + code),
            reinterpret_cast<const float*>(bank.scales + scale)};
}

template <int In>
__device__ float block_scale(const Matrix& matrix, int row, int column) {
    return matrix.scales[(row / 128) * (In / 128) + column / 128];
}

__global__ void gate_up(const __nv_bfloat16* input, ExpertMatrixDeviceView bank,
                        const __nv_bfloat16* shared, const int* ids, ExpertSubsetKind subset,
                        const int* mask, kernel::TokenValidity valid, float* product) {
    const int assignment = blockIdx.y, token = assignment / Routes, route = assignment % Routes;
    if (!valid.contains(token)) return;
    const bool is_shared = route == K;
    const int expert = is_shared || subset == ExpertSubsetKind::None ? -1 : ids[token * K + route];
    if (!is_shared && !kernel::expert_in_subset(subset, mask, expert)) return;
    const auto matrix = is_shared ? Matrix{} : expert_matrix(bank, expert);
    const int row = blockIdx.x * 4 + threadIdx.x / Warp, lane = threadIdx.x % Warp;
    float g = 0.F, u = 0.F;
    for (int k = lane; k < H; k += Warp) {
        const auto x = __bfloat162float(input[std::int64_t(token) * H + k]);
        const auto gate_index = std::int64_t(row) * H + k;
        const auto up_index = gate_index + std::int64_t(I) * H;
        const auto gate = is_shared ? __bfloat162float(shared[gate_index])
                                    : common::decode_e4m3(matrix.codes[gate_index]) *
                                          block_scale<H>(matrix, row, k);
        const auto up = is_shared ? __bfloat162float(shared[up_index])
                                  : common::decode_e4m3(matrix.codes[up_index]) *
                                        block_scale<H>(matrix, row + I, k);
        g = fmaf(x, gate, g);
        u = fmaf(x, up, u);
    }
    g = common::warp_reduce_sum(g);
    u = common::warp_reduce_sum(u);
    if (!lane) product[std::int64_t(assignment) * I + row] = common::silu(g) * u;
}

__global__ void down(const float* product, ExpertMatrixDeviceView bank,
                     const __nv_bfloat16* shared, const int* ids, const float* coefficients,
                     const float* shared_coefficient, ExpertSubsetKind subset, const int* mask,
                     kernel::BfloatResult output) {
    constexpr int Rows = 4;
    __shared__ float terms[Routes][Rows];
    const int token = blockIdx.y, route = threadIdx.x / Warp, lane = threadIdx.x % Warp;
    const bool live = output.is_live(token);
    const bool is_shared = route == K;
    float sum[Rows]{};
    const int expert = !live || is_shared || subset == ExpertSubsetKind::None
                         ? -1 : ids[token * K + route];
    if (live && (is_shared || kernel::expert_in_subset(subset, mask, expert))) {
        const auto matrix = is_shared ? Matrix{} : expert_matrix(bank, expert);
        const auto* x = product + (std::int64_t(token) * Routes + route) * I;
        for (int k = lane; k < I; k += Warp) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int row = blockIdx.x * Rows + r;
                const auto index = std::int64_t(row) * I + k;
                const auto w = is_shared ? __bfloat162float(shared[index])
                                         : common::decode_e4m3(matrix.codes[index]) *
                                               block_scale<I>(matrix, row, k);
                sum[r] = fmaf(x[k], w, sum[r]);
            }
        }
        const auto alpha = is_shared ? shared_coefficient[token] : coefficients[token * K + route];
#pragma unroll
        for (int r = 0; r < Rows; ++r) sum[r] = alpha * common::warp_reduce_sum(sum[r]);
    }
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) terms[route][r] = sum[r];
    }
    __syncthreads();
    if (threadIdx.x < Rows) {
        const auto index = std::int64_t(token) * H + blockIdx.x * Rows + threadIdx.x;
        float result = output.initial(index, live);
#pragma unroll
        for (int j = 0; j < Routes; ++j) result += terms[j][threadIdx.x];
        output.store(index, result, live);
    }
}
} // namespace

void launch(const Tensor& input, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
            ExpertSubset subset, const ScaledSwiGLUTerm& shared, MoeEpilogue mode, Tensor& output,
            const Tensor& activation, kernel::TokenValidity valid, CudaExecutionView execution) {
    auto* scratch = static_cast<float*>(activation.data);
    const auto* ids = static_cast<const int*>(routes.ids.data);
    const auto* mask = static_cast<const int*>(subset.mask.data);
    gate_up<<<dim3(I / 4, input.ne[1] * Routes), 128, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(input.data), experts.bank.gate_up,
        static_cast<const __nv_bfloat16*>(shared.weights.gate_up.weight.qdata),
        ids, subset.kind, mask, valid, scratch);
    CUDA_CHECK(cudaGetLastError());
    kernel::BfloatResult result{static_cast<__nv_bfloat16*>(output.data),
                                mode == MoeEpilogue::AddResidual, valid};
    down<<<dim3(H / 4, input.ne[1]), Routes * Warp, 0, execution.stream()>>>(
        scratch, experts.bank.down, static_cast<const __nv_bfloat16*>(shared.weights.down.weight.qdata),
        ids, static_cast<const float*>(routes.coefficients.data),
        static_cast<const float*>(shared.coefficients.data), subset.kind, mask, result);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace fp8_f32
} // namespace ninfer::ops::detail::moe_complete
