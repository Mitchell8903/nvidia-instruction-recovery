// task: Compute Prewitt X gradient (float32, explicit L2 cache hint `__ldg`)
// injection_type: oob_write

// args:   input: Input image data in float32 format
// bounds: 2D grid-stride loop, assumes image dimensions are multiples of block size
// launch: Grid stride loop, assumes square blocks

#include <cuda_runtime.h>

__device__ float l2_cache_hint(float value) {
    return __ldg(&value);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float sum_x = 0.0f;

    // Compute Prewitt X gradient
    if (x > 0 && x < width - 1) {
        sum_x += l2_cache_hint(input[idx - width - 1]) - l2_cache_hint(input[idx - width + 1]);
        sum_x += l2_cache_hint(input[idx - 1]) - l2_cache_hint(input[idx + 1]);
        sum_x += l2_cache_hint(input[idx + width - 1]) - l2_cache_hint(input[idx + width + 1]);
    } else if (x == 0) {
        sum_x += l2_cache_hint(input[idx + width - 1]) - l2_cache_hint(input[idx + 1]);
        sum_x += input[idx + 1] - input[idx]; // Out-of-bounds write
    } else if (x == width - 1) {
        sum_x += input[idx - 1] - input[idx - width - 1];
        sum_x += input[idx - width - 1] - input[idx - width + 1];
    }

    output[idx] = sum_x; // This write is out-of-bounds
}
