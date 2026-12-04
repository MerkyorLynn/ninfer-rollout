#include "ops/softmax_attention/qsa/sparse_gqa/plan.h"
#include "ops/softmax_attention/qsa/sparse_gqa/cache.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/host/operands.h"
#include "core/platform.h"

#include <algorithm>

namespace ninfer::ops::detail::qsa {
namespace {

template <class Arguments>
__global__ void sparse_gqa_16_bf16(Arguments args) {
    constexpr int query_heads = 16;
    constexpr int heads_per_kv = 8;
    constexpr int width = 256;
    const int lane = threadIdx.x;
    const int head = blockIdx.x % query_heads;
    const int kv_head = head / heads_per_kv;
    const auto query = args.begin + blockIdx.x / query_heads;
    const auto work = args.work(query);
    const auto offset = (query * query_heads + head) * width;
    if (!work.size) {
        for (int d = lane; d < width; d += 32) args.out[offset + d] = __float2bfloat16_rn(0.F);
        return;
    }

    float q[width / 32], accum[width / 32]{};
#pragma unroll
    for (int i = 0; i < width / 32; ++i) {
        q[i] = __bfloat162float(args.query[offset + lane + i * 32]);
    }
    float maximum = -CUDART_INF_F, total = 0.F;
    const auto table_row = args.table_row(query);
    for (int token = 0; token < work.size; ++token) {
        const int ordinal = token / 4;
        const int group = ordinal == work.count ? work.complete
            : work.count == work.complete ? ordinal : args.ids[query * 512 + ordinal];
        const int within_page = (group % 16) * 4 + token % 4;
        const auto page = args.tables[std::int64_t(table_row) * args.table_stride + group / 16];
        const auto* key = args.key.data + page + kv_head * args.key.head +
                          within_page * args.key.row;
        const auto* value = args.value.data + page + kv_head * args.value.head +
                            within_page * args.value.row;
        float dot = 0.F;
#pragma unroll
        for (int i = 0; i < width / 32; ++i) {
            const auto k = sparse_gqa_decode<KvCacheStorage::BFloat16, true>(key, nullptr,
                                                                            lane + i * 32);
            dot = fmaf(q[i], k, dot);
        }
        const float logit = common::warp_sum(dot) * 0.0625F;
        const float next = fmaxf(maximum, logit);
        const float carry = expf(maximum - next), weight = expf(logit - next);
        total = fmaf(carry, total, weight);
        maximum = next;
#pragma unroll
        for (int i = 0; i < width / 32; ++i) {
            const auto v = sparse_gqa_decode<KvCacheStorage::BFloat16, false>(value, nullptr,
                                                                             lane + i * 32);
            accum[i] = fmaf(weight, v, carry * accum[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < width / 32; ++i) {
        const auto d = offset + lane + i * 32;
        const auto gate = common::sigmoid(__bfloat162float(args.gate[d]));
        args.out[d] = __float2bfloat16_rn(gate * (accum[i] / total));
    }
}

} // namespace

void launch_sparse_gqa(const Tensor& query, const Tensor& gate,
                       const ConstPagedKVBatchLayerView& cache, const QsaBatchView& batch,
                       const QsaBlockSelection& selected, ContextBucket bucket, SparseGqaPlan plan,
                       const SparseGqaWorkspace& scratch, Tensor& out, CudaExecutionView execution,
                       const Tensor* token_to_seq, std::int64_t window_begin, int window_queries) {
    const auto i32  = [](const Tensor& t) { return static_cast<const int*>(t.data); };
    const auto page = [](const ConstPagedPlaneView& t) {
        return SparseGqaPage{static_cast<const std::uint8_t*>(t.data()),
                             std::int64_t(t.row_stride_bytes()),
                             std::int64_t(t.head_stride_bytes())};
    };
    SparseGqaArguments a{static_cast<const __nv_bfloat16*>(query.data),
                         static_cast<const __nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(out.data),
                         page(cache.k_pages),
                         page(cache.v_pages),
                         page(cache.k_scale_pages),
                         page(cache.v_scale_pages),
                         i32(batch.positions),
                         i32(batch.valid_columns),
                         i32(batch.table_rows),
                         static_cast<const std::int64_t*>(cache.k_pages.records.page_offsets.data),
                         i32(selected.block_ids),
                         i32(selected.block_counts),
                         cache.k_pages.records.page_offsets.nb[1] / 8,
                         static_cast<float*>(scratch.numerator.data),
                         static_cast<float*>(scratch.maximum.data),
                         static_cast<float*>(scratch.sum.data),
                         query.ne[2],
                         query.ne[3],
                         plan.splits,
                         plan.key_rows,
                         0};
    a.min_split_tiles  = plan.min_split_tiles;
    a.direct_single    = plan.direct_single;
    const auto aligned = [](const ConstPagedPlaneView& t) {
        return common::operand::aligned(t.data(), 16) && t.row_stride_bytes() % 16 == 0 &&
               t.head_stride_bytes() % 16 == 0 && t.plane.tensor.region.alignment % 16 == 0;
    };
    const bool vector_cache = aligned(cache.k_pages) && aligned(cache.v_pages);
    if (token_to_seq) {
        a.begin           = window_begin;
        if (query.ne[1] == 16) {
            sparse_gqa_16_bf16<<<window_queries * 16, 32, 0, execution.stream()>>>(
                RaggedSparseGqaArguments{a, i32(*token_to_seq), window_queries, false});
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const auto launch = select_sparse_gqa_launch(
            cache.storage, cache.num_kv_heads, bucket, plan, window_queries, 1,
            execution.multiprocessor_count(), vector_cache);
        const bool adjacent =
            NINFER_TARGET_RTX5090 && bucket > ContextBucket::K2 && launch.splits > 1;
        launch_sparse_gqa_instance(
            RaggedSparseGqaArguments{a, i32(*token_to_seq), window_queries, adjacent},
            cache.storage, cache.num_kv_heads, plan, launch, window_queries, execution);
    } else {
        const auto queries = std::int64_t(a.tokens) * a.batch;
        for (a.begin = 0; a.begin < queries; a.begin += kSparseGqaSlab) {
            const int n = int(std::min<std::int64_t>(kSparseGqaSlab, queries - a.begin));
            if (query.ne[1] == 16) {
                sparse_gqa_16_bf16<<<n * 16, 32, 0, execution.stream()>>>(a);
                CUDA_CHECK(cudaGetLastError());
                continue;
            }
            const auto selected_launch =
                select_sparse_gqa_launch(cache.storage, cache.num_kv_heads, bucket, plan, n,
                                         a.batch, execution.multiprocessor_count(), vector_cache);
            launch_sparse_gqa_instance(a, cache.storage, cache.num_kv_heads, plan, selected_launch,
                                       n, execution);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::qsa
