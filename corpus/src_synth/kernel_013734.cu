// task: TV regularization, half, for real-time applications
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float apply_tv_regularization(float* data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return 0.0f;

    float regularization = 0.0f;

    // Right and Down derivatives
    if (x < width - 1) {
        regularization += abs(data[y * width + x + 1] - data[y * width + x]);
    }
    if (y < height - 1) {
        regularization += abs(data[(y + 1) * width + x] - data[y * width + x]);
    }

    return regularization;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * height) return;

    // Apply TV regularization
    float tv_reg = apply_tv_regularization(input, width, height);

    // Store result
    output[idx] = tv_reg;
}
