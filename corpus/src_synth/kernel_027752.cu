// task: Adaptive filter strength calculation for deblocking using variance (int8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, variances: variance data for each pixel, filter_strengths: output filter strength data
// bounds: input and variances have the same dimensions (width * height), filter_strengths has the same dimensions (width * height)
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y

__device__ float calculate_filter_strength(int8_t pixel_value, int8_t variance) {
    // Calculate filter strength based on variance
    return fmaxf(0.0f, (variance * 0.1f));
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* variances, float* filter_strengths, long long width, long long height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return; // Bounds check

    int8_t pixel_value = input[idy * width + idx];
    int8_t variance = variances[idy * width + idx];

    filter_strengths[idy * width + idx] = calculate_filter_strength(pixel_value, variance); // WAW race here
}
