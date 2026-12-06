// task: Compute block-wise intra-prediction for 4x4 blocks (H.264 style, 9 modes, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   y_block: pointer to output Y block of size 16 elements, x_block: pointer to input X block of size 16 elements
// bounds: y_block and x_block must be at least 4x4 blocks in size
// launch: gridDim.x * blockDim.x >= 2, gridDim.y * blockDim.y >= 2

extern "C" __global__ void kernel_entry(int* y_block, const int* x_block) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx < 4 || idy < 4) return;

    const int offset = idy * 4 + idx;
    int block[16];

    // Load 4x4 block into shared memory
    __shared__ int s_block[16];
    s_block[offset] = x_block[offset]; // Original line
    __syncthreads();

    // Intra-prediction using H.264 style modes
    switch ((idy - 1) * 3 + (idx - 1)) {
        case 0: y_block[offset] = s_block[offset]; break; // DC mode
        case 1: y_block[offset] = s_block[offset - 1]; break; // left mode
        case 2: y_block[offset] = s_block[offset - 4]; break; // top mode
        case 3: y_block[offset] = (s_block[offset - 1] + s_block[offset - 4]) / 2; break; // DC prediction with left and top
        case 4: y_block[offset] = (s_block[offset - 1] + s_block[offset - 5]) / 2; break; // horizontal mode
        case 5: y_block[offset] = (s_block[offset - 4] + s_block[offset - 8]) / 2; break; // vertical mode
        case 6: y_block[offset] = (s_block[offset - 1] + s_block[offset - 4] + s_block[offset - 5] + s_block[offset - 8]) / 4; break; // diagonal down right mode
        case 7: y_block[offset] = (s_block[offset - 1] + s_block[offset - 2] + s_block[offset - 5] + s_block[offset - 6]) / 4; break; // diagonal up right mode
        case 8: y_block[offset] = (s_block[offset - 1] + s_block[offset - 4] + s_block[offset - 5] + s_block[offset - 9] + s_block[offset - 12]) / 5; break; // diagonal down left mode
    }
}
