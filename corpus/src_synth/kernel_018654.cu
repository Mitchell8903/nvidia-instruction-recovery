// task: Seed watershed markers from a binary mask for `float` initialization
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mask (input), width (input), height (input), output (output)
// bounds: 0 <= x < width, 0 <= y < height
// launch: 1D grid of blocks, each block processes a row

extern "C" __global__ void kernel_entry(const float* __restrict__ mask, int width, int height, float* __restrict__ output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[idx] = mask[idx];
    }
}
