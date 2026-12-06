// task: Apply a threshold to 2D wavelet coefficients with different values per subband (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float apply_threshold(float value, float threshold) {
    return value > threshold ? value : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* thresholds, int width, int height, int subband) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    output[idx] = apply_threshold(input[idx], thresholds[subband]); // Removed atomic operation
}
