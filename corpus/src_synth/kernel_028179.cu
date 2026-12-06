// task: Batched windowing with coefficients stored in global constant memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data (input float array), window_size (int), num_windows (int), coeffs (constant float array)
// bounds: 0 <= i < num_windows, 0 <= j < window_size
// launch: 1 block, grid stride loop

__device__ float apply_coeffs(const float* __restrict__ data, const float* __restrict__ coeffs, int i, int window_size) {
    float result = 0.0f;
    for (int j = 0; j < window_size; ++j) {
        result += data[i * window_size + j] * coeffs[j];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ data, const float* __restrict__ coeffs, float* __restrict__ output, int num_windows, int window_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= num_windows) {  // Modified line
        output[i] = apply_coeffs(data, coeffs, i, window_size);
    }
}
