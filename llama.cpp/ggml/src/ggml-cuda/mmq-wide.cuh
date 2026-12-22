#pragma once

#include "common-context.cuh"

// Whether the wide MMQ takes the MUL_MAT: IQ2_XS or IQ3_S src0 with batches that fill most of its 128-column tiles.
bool ggml_cuda_should_use_mmq_wide(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_q_wide(ggml_backend_cuda_context & ctx,
                              const ggml_tensor *         src0,
                              const ggml_tensor *         src1,
                              ggml_tensor *               dst);
