// task: Diffuse a chemical signal on a 2D grid (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input signal as float pointer
// bounds: grid size must be positive, shared memory size at least 16x16
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float interpolate(float top_left, float top_right, float bottom_left, float bottom_right, float x, float y) {
    return top_left * (1 - x) * (1 - y) +
           top_right * x * (1 - y) +
           bottom_left * (1 - x) * y +
           bottom_right * x * y;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    const int idx = row * width + col;
    const float top_left = row > 0 && col > 0 ? input[idx - width - 1] : 0.0f;
    const float top_right = row > 0 && col < width - 1 ? input[idx - width + 1] : 0.0f; // Out-of-bounds read
    const float bottom_left = row < height - 1 && col > 0 ? input[idx + width - 1] : 0.0f;
    const float bottom_right = row < height - 1 && col < width - 1 ? input[idx + width + 1] : 0.0f;

    output[idx] = interpolate(top_left, top_right, bottom_left, bottom_right, 0.5f, 0.5f);
}
