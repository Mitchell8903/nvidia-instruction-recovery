// task: Calculate pixel differences for 9x8 grayscale image (dHash prelude)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 8) return; // Bounds check

    long long hash = 0;

    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 9; ++i) {
            const int idx1 = (y + j) * width + x + i;
            const int idx2 = (y + j) * width + x + i + 1;
            hash |= ((input[idx1] > input[idx2]) << (63 - (j * 9 + i)));
        }
    }

    if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence

    output[y] = hash >> 56; // Store the most significant byte of the hash
}
