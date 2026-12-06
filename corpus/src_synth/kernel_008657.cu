// task: Image padding (float, replicate border)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: input image width, height: input image height
// bounds: width and height are non-negative
// launch: grid stride loop, width * height threads

__device__ float safe_access(float* array, long long x, long long y, long long width) {
    if (x < 0) return array[0];
    if (y < 0) return array[0];
    if (x >= width) return array[(width - 1) * width + width - 1];
    return array[y * width + x];
}

extern "C" __global__ void kernel_entry(float* input, float* output, long long width, long long height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    // Inject WAW data race
    output[y * width + x] = safe_access(input, x, y, width); // Non-atomic write instead of atomicAdd
}
