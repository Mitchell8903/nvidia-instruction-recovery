// task: Quantize 8x8 block with adaptive quantization step size based on local activity (float)
// injection_type: divergent_thread

// args:   input_data: float* - Pointer to input data
// bounds: gridDim.x * blockDim.x == 64, blockDim.y == 1, gridDim.y == 8
// launch: linearly indexed

#include <cuda_runtime.h>

__device__ float adaptive_quantize(float value, float local_activity) {
    if (local_activity > 0.5f) return floor(value / 2.0f);
    else return round(value);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float* local_activity) {
    const int idx = threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (idx >= 8 || row >= 64) return;

    float value = input_data[row * 8 + idx];
    float act_value = local_activity[row * 8 + idx];

    if (threadIdx.x < 4) { __syncthreads(); } // Barrier divergence: only first half of threads call it

    output_data[row * 8 + idx] = adaptive_quantize(value, act_value);
}
