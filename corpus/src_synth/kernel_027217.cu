// task: Perform 8x8 Forward Integer DCT (JPEG baseline, int, global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image pixels (char), dst: output DCT coefficients (int)
// bounds: src must be at least 8x8 pixels
// launch: grid stride loop with block size 8x8

extern "C" __global__ void kernel_entry(char* src, int* dst) {
    const int width = 8;
    const int height = 8;

    // Global indices
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row >= height || col >= width) return;

    int block[64];
    __shared__ int s_block[64];

    // Load data into shared memory
    long long linear_idx = row * width + col;
    for (int i = 0; i < 8; ++i) {
        s_block[i * 8 + threadIdx.x] = static_cast<int>(src[linear_idx + i * width]);
    }
    __syncthreads();

    // Forward DCT
    for (int k = 0; k < 8; ++k) {
        block[k] = 0;
        for (int n = 0; n < 8; ++n) {
            block[k] += s_block[n * 8 + threadIdx.x] * cos((2 * n + 1) * (threadIdx.y + 0.5) * k * M_PI / 16);
        }
    }

    // Store result in global memory
    dst[row * width + col + 1] = block[threadIdx.x];  // Out-of-bounds write here
}
