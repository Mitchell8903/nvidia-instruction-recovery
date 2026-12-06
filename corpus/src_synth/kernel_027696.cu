// task: Apply 1D DCT on columns of 8x8 block (int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input data, type: int16, layout: 2D column-major, bounds: width=8, height=nBlocks*blockSize, blockSize=8
// bounds: width=8, height=nBlocks*blockSize, blockSize=8
// launch: gridDim.x * blockDim.y == nBlocks, gridDim.y = 1, blockDim.x = blockSize

extern "C" __global__ void kernel_entry(int16_t *input, int16_t *output) {
    const int width = 8;
    const int height = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= height) return;

    __shared__ float shared_input[width];
    __shared__ float shared_output[width];

    // Load data into shared memory
    for (int i = 0; i < width; ++i) {
        int global_idx = idx * width + i;
        if (global_idx < height * width) {
            shared_input[i] = input[global_idx];
        } else {
            shared_input[i] = 0.0f;
        }
    }

    // __syncthreads();  // Removed synchronization barrier

    // Perform DCT on the column
    for (int k = 0; k < width; ++k) {
        float sum = 0.0f;
        for (int n = 0; n < width; ++n) {
            sum += shared_input[n] * cos(M_PI / (2 * width) * (2 * n + 1) * k);
        }
        shared_output[k] = sum * sqrt(1.0f / width);
    }

    // __syncthreads();  // Removed synchronization barrier

    // Store the result back to global memory
    for (int i = 0; i < width; ++i) {
        int global_idx = idx * width + i;
        if (global_idx < height * width) {
            output[global_idx] = static_cast<int16_t>(shared_output[i]);
        }
    }
}
