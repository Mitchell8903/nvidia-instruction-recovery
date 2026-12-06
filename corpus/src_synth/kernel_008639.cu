// task: Grayscale conversion (luminance with custom weights, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float r, float g, float b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Bounds check
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    // Convert to grayscale using custom weights
    output[idx] = r * input[3 * idx] + g * input[3 * idx + 1] + b * input[3 * idx + 2];
}
