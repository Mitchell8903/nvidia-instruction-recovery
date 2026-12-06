// task: Compute block-wise variance of DCT coefficients (float, for each 8x8 block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input array of float values representing DCT coefficients
// bounds: Each block processes an 8x8 block of data
// launch: gridDim.x * blockDim.x = number of blocks, each block processes one 8x8 block
extern "C" __global__ void kernel_entry(float* d_input) {
    const int block_size = 8;
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    float block_data[block_size * block_size];
    
    // Load data into shared memory
    for (int i = 0; i < block_size; ++i) {
        if (tid + i < blockDim.x * gridDim.x) {
            int idx = tid + i;
            int row = idx / block_size;
            int col = idx % block_size;
            block_data[row * block_size + col] = d_input[idx];
        } else {
            block_data[i] = 0.0f; // Pad with zeros if out of bounds
        }
    }

    __syncthreads();

    // Compute variance
    float sum = 0.0f, sum_squares = 0.0f;
    for (int i = 0; i < block_size * block_size + 1; ++i) { // Loop upper-bound one past the end
        sum += block_data[i]; // Read out-of-bounds here
        sum_squares += block_data[i] * block_data[i];
    }

    __syncthreads();

    float mean = sum / (block_size * block_size);
    float variance = (sum_squares - sum * sum / (block_size * block_size)) / (block_size * block_size - 1);

    // Store the result in global memory
    if (tid < block_size) {
        int row = tid / block_size;
        int col = tid % block_size;
        d_input[tid] = variance;
    }
}
