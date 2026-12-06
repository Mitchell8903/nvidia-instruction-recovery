// task: Adaptive Gamma Correction for image pre-processing (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float gammaCorrect(float value, float gamma) {
    if (value <= 0.0f) return 0.0f;
    if (value >= 1.0f) return 1.0f;
    return pow(value, gamma);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    long long row = idx / width;
    long long col = idx % width;

    // WAW data race vulnerability introduced here
    output[idx] = gammaCorrect(input[idx], gamma); // Removed atomic guard
}
