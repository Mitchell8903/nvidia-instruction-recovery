// task: Perform an adaptive block-level DPCM on 8x8 blocks (spatial prediction, int, based on texture)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_block[64]: Previous 8x8 block for prediction
// bounds: gridDim.x and blockDim.x must be powers of two, 1 <= blockDim.y <= 8, blockIdx.x * blockDim.x + threadIdx.x < width
// launch: (width / blockDim.x) x (height / 8)
extern "C" __global__ void kernel_entry(int* prev_block, int* curr_block, int* output, int width) {
    // Load previous block into shared memory
    extern __shared__ int s_prev[64];
    long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx < width) {
        for (int i = 0; i < 8; ++i) {
            s_prev[i * 8 + threadIdx.x] = prev_block[idx + i * width];
        }
    }

    // Perform DPCM on the current block
    long long curr_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (curr_idx < width) {
        __syncthreads(); // Moved sync before read to introduce race
        for (int i = 0; i < 8; ++i) {
            int diff = curr_block[curr_idx + i * width] - s_prev[i * 8 + threadIdx.x];
            output[curr_idx + i * width] = diff;
        }
    }
}
