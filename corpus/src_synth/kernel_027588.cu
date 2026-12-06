// task: Build Huffman table for 1D array of int16 symbols (global reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   symbols - input array of symbols (int16)
// bounds: symbols is at least size blockDim.x * gridDim.x
// launch: each thread processes one symbol, no synchronization needed between threads

__device__ int16_t get_symbol(int16_t* symbols, long long idx) {
    return symbols[idx];
}

extern "C" __global__ void kernel_entry(int16_t* symbols) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int16_t symbol = get_symbol(symbols, global_idx);

    // Perform reduction to build Huffman table
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {  // Removed __syncthreads()
            symbols[global_idx] += symbols[global_idx + offset];
        }
    }

    // The first thread in each block stores the result
    if (threadIdx.x == 0) {
        symbols[blockIdx.x] = symbols[global_idx];
    }
}
