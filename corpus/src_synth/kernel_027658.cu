// task: Motion vector prediction for B-frame using block-above-left (int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input motion vectors of size 4x4 blocks, type int16_t
// bounds: gridDim.x * blockDim.x must be at least the width of in_data
// launch: 2D launch with (width/16, height) threads
extern "C" __global__ void kernel_entry(int16_t* in_data, int16_t* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int16_t shared_block[4][4];

    // Load block-above-left motion vector
    if (y > 0 && x > 0) {
        const int16_t* block_above_left = &in_data[(y - 1) * width + (x - 1)];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                shared_block[i][j] = block_above_left[i * width + j];
            }
        }
    } else {
        // Initialize out of bounds with zero
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                shared_block[i][j] = 0;
            }
        }
    }

    // Remove the sync thread to introduce WAR race
    // __syncthreads();

    // Calculate motion vector prediction
    if (y > 1 && x > 1) {
        int16_t mv_pred = shared_block[2][2] + shared_block[3][2] - shared_block[1][1] - shared_block[2][1];
        out_data[y * width + x] = mv_pred;
    } else {
        out_data[y * width + x] = 0;
    }
}
