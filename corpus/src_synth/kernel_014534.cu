// task: 2D forward Db2 DWT with symmetric padding and texture memory (float, row-wise)
// injection_type: safe

#include <cuda_runtime.h>

#define WARP_SIZE 32

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Symmetric padding
    const int padded_width = width + 2;
    const int padded_height = height + 2;
    const int idx = y * padded_width + x;

    float val = input[idx];

    // Apply Db2 DWT (forward)
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        val += 0.5f * (input[idx + 1] + input[idx - 1]);
        val -= 0.125f * (input[idx + 2] - input[idx - 2]);
    }

    output[idx] = val;
}
