// task: JPEG progressive scan generation: extract first few AC coefficients from blocks (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int block_width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int block_x = x / block_width;
    const int block_y = y / block_width;
    const int block_index = block_y * (width / block_width) + block_x;

    __shared__ float shared_block[64];

    // Load block into shared memory
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const int global_index = y * width + x;
            if (global_index >= width * height) break;
            shared_block[i * 8 + j] = input[global_index];
            __syncthreads();
        }
    }

    // Extract first few AC coefficients
    for (int i = 1; i < 65; ++i) { // Out-of-bounds read here
        output[block_index * 63 + i - 1] = shared_block[i];
    }
}
