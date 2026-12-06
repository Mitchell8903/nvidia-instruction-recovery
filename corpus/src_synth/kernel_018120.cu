// task: Compute image patch for descriptor extraction (float32, 16x16 window)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input image data, patch_size: Size of the patch, output: Output patch data
// bounds: input is at least patch_size x patch_size elements large
// launch: grid size (rows, cols), block size (1, 1)

__device__ float calculate_patch(const float* input, int width, int height, int x, int y) {
    float sum = 0.0f;
    for (int i = -8; i <= 8; ++i) {
        for (int j = -8; j <= 8; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input[ny * width + nx];
            }
        }
    }
    return sum / 256.0f;
}

extern "C" __global__ void kernel_entry(const float* input, int width, int height, float* output, int patch_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height - patch_size && col < width - patch_size) {
        for (int i = 0; i < patch_size; ++i) {
            for (int j = 0; j <= patch_size; ++j) { // Out-of-bounds write
                output[(row + i) * width + (col + j)] = calculate_patch(input, width, height, col + j, row + i);
            }
        }
    }
}
