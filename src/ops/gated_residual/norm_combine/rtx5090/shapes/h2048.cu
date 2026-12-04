#include "ops/gated_residual/norm_combine/launch.cuh"
#include "ops/gated_residual/norm_combine/rtx5090/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc {

void launch_h2048(Form form, Operands operands, CudaExecutionView execution) {
    switch (form) {
    case Form::ExpandNorm:
        return launch_norm_rows<2048, Form::ExpandNorm>(operands, execution);
    case Form::GroupedNorm:
        return launch_norm_rows<2048, Form::GroupedNorm>(operands, execution);
    case Form::Combine:
        return launch_combine<2048, Form::Combine>(operands, execution);
    case Form::CombineNorm:
        return launch_norm_rows<2048, Form::CombineNorm>(operands, execution);
    case Form::AddNorm:
        return launch_norm_rows<2048, Form::AddNorm>(operands, execution);
    }
    throw std::logic_error("gated residual: invalid form");
}
} // namespace ninfer::ops::detail::hc
