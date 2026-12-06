// task: Generate uniform float numbers (Xorshift64*) into shared memory per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift64*
// bounds: grid and block size can vary
// launch: one thread per block

__device__ unsigned long long xorshift64star(unsigned long long x) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685890625ULL; // Magic number for 32-bit unsigned
}

extern "C" __global__ void kernel_entry(unsigned long long* shared_memory, unsigned long long seed) {
    const int tid = threadIdx.x;

    // Initialize shared memory
    shared_memory[tid] = seed + tid;
    __syncthreads();

    // Fill shared memory with Xorshift64* numbers
    for (int i = 0; i < blockDim.x; ++i) {
        shared_memory[tid] = xorshift64star(shared_memory[tid]); // Removed conditional check
    }

    __syncthreads();
}
