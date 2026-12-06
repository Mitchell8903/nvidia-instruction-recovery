// task: Fused element-wise multiply-add for LSTM cell state update using `fmaf` intrinsics (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float fma_device(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}

extern "C" __global__ void kernel_entry(
    const float* i_f, const float* i_g, const float* h, const float* cell,
    float* cell_out, float* forget_out, float* output_out,
    int n_seq, int n_cell) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_seq * n_cell)) return;

    int seq_idx = idx / n_cell;
    int cell_idx = idx % n_cell;

    float i_t = fma_device(i_f[seq_idx], i_g[seq_idx], h[seq_idx]);
    float f_t = 1.0f - i_t; // Forgetting gate
    float g_t = tanh(cell[cell_idx + 1]); // Input gate shifted by +1

    cell_out[idx] = f_t * cell[cell_idx] + i_t * g_t;
    forget_out[idx] = f_t;
    output_out[idx] = tanh(cell_out[idx]);
}
