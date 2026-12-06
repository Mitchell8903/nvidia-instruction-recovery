// task: Rectification map generation (float, polynomial model)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float poly3(float x, const float* coeffs) {
    return coeffs[0] + coeffs[1] * x + coeffs[2] * x * x + coeffs[3] * x * x * x;
}

extern "C" __global__ void kernel_entry(int width, int height, float scale, const float* input_coeffs, const float* output_coeffs, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float x = (float)(threadIdx.x % width) / (width - 1.0f);
    float y = (float)(threadIdx.y) / (height - 1.0f);

    float u = poly3(x, input_coeffs) * scale;
    float v = poly3(y, input_coeffs) * scale;

    int output_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (output_idx >= width * height) return;

    if (threadIdx.x < 128) { __syncthreads(); }
    output[output_idx] = (u - 0.5f) * width + 0.5f;
    output[output_idx + width * height] = (v - 0.5f) * height + 0.5f;
}
