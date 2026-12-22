#pragma once

#include "common-context.cuh"

// Whether the int8 kernel takes the FLASH_ATTN_EXT: batches of more than 8 tokens with quantized K/V that are read through kv_rows.
// The kernel needs less extra memory behind dst than the f16 MMA kernel, so ggml_cuda_flash_attn_ext_get_alloc_size does not depend on it.
bool ggml_cuda_flash_attn_ext_should_use_int8(int cc, const ggml_tensor * dst);

void ggml_cuda_flash_attn_ext_int8(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
