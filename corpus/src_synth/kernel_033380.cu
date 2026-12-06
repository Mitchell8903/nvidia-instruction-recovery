// task: Generate 2048-bit random `unsigned int` array using PCG (batched, shared state)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out - output array of 2048-bit random unsigned ints, grid_size - number of threads in the grid, block_size - number of threads per block
// bounds: grid_size * block_size must be less than or equal to 1024
// launch: [grid_size, block_size] must result in exactly 1024 threads
extern "C" __global__ void kernel_entry(unsigned int* out, const unsigned int grid_size, const unsigned int block_size) {
    __shared__ unsigned int shared_state[3];
    if (threadIdx.x == 0) {
        // Initialize shared state for PCG generator
        shared_state[0] = blockIdx.x; // seed
        shared_state[1] = 4294967295; // multiplier
        shared_state[2] = 3624360087; // increment
    }
    __syncthreads();

    unsigned int state = shared_state[0];
    for (unsigned int i = threadIdx.x; i <= grid_size * block_size; i += blockDim.x) { // Changed from < to <=
        // PCG-XSH-RS-128 random number generation
        state = (state * 6364136223746393255ULL + 1442695040888963407ULL) & 0xFFFFFFFFFFFFFFFF;
        out[i] = state >> 32; // Upper 32 bits
    }
}
