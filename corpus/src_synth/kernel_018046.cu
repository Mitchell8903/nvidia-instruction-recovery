// task: Compute Gaussian blur 1D vertical (float32, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int kernel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;
    const int half_kernel = kernel_size / 2;
    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -half_kernel; i <= half_kernel; ++i) {
        const int row = y + i;
        if (row < 0 || row >= height) continue;

        float weight = expf(-(i * i) / (2.0f * half_kernel * half_kernel));
        sum += input[row * width + x] * weight; // Out-of-bounds read here
        weight_sum += weight;
    }

    output[idx] = sum / weight_sum;
}
