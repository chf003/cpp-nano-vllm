#pragma once

#include <cstdint>
namespace kernels {

using u32 = uint32_t;
using f32 = float;

void cpu_cholesky_decompose(const f32 *A, f32 *L, u32 N);
void cpu_cholesky(const f32 *A, const f32 *y, f32 *x, u32 N);

} // namespace kernels
