// task: Batched 8x8 DCT on 32x32 float image tiles for pHash (global memory output)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to the input 32x32 tile of floats, output: Pointer to the output global memory location for DCT coefficients
// bounds: Each block processes a 4x4 sub-tile of the input image
// launch: Launch with grid size (8, 8) and block size (4, 4)

extern "C" __global__ void kernel_entry(float* input, float* output) {
    // Calculate global indices
    int tileX = blockIdx.x * blockDim.x + threadIdx.x;
    int tileY = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for input tile
    if (tileX >= 32 || tileY >= 32) return;

    // Calculate sub-tile indices within the block
    int x = threadIdx.x % 4;
    int y = threadIdx.y % 4;

    // Load DCT coefficients from global memory
    float u = input[tileY * 32 + tileX];
    float v = input[(tileY + 16) * 32 + tileX];
    float w = input[tileY * 32 + (tileX + 16)];
    float x0 = input[(tileY + 16) * 32 + (tileX + 16)];

    // Compute DCT coefficients
    float c = cosf((2 * y + 1) * M_PI * tileY / 32);
    float s = sinf((2 * x + 1) * M_PI * tileX / 32);

    // Store DCT coefficients in global memory (out-of-bounds write)
    output[tileY * 64 + tileX + 1] = u * c * s;
}
