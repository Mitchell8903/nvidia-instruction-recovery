// task: Apply spectral rendering for color with 8 spectral bins (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    float color[8] = {0.0f};

    for (int i = 0; i <= 8; ++i) { // Out-of-bounds read here
        color[i] = input[idx * 8 + i];
    }

    // Apply spectral rendering
    float result = 0.0f;
    for (int i = 0; i < 8; ++i) {
        result += color[i] * color[i];
    }
    output[idx] = result;
}
