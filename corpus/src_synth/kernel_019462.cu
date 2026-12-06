// task: Cost volume normalization (float, to range [0,1])
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float min_val = 1.0f / 0.0f; // Positive infinity
    float max_val = -1.0f / 0.0f; // Negative infinity

    #pragma unroll
    for (int i = 0; i < width * height; ++i) {
        min_val = fminf(min_val, input[i]);
        max_val = fmaxf(max_val, input[i]);
    }

    __syncthreads();

    if (idx < width * height) {
        output[idx] = (input[idx] - min_val) / (max_val - min_val);
    }
}
