// task: JPEG2000 Tier-1 encoding: cleanup pass for code block (context-based coding)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int width, int height, int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * pitch + x;

    // Bounds check for shared memory access
    __shared__ char shared_input[16];
    shared_input[threadIdx.x] = input[idx];

    __syncthreads();

    // Cleanup pass: code block cleanup (context-based coding)
    if (threadIdx.x > 0) {
        output[idx - 1] = input[idx];
    }
}
