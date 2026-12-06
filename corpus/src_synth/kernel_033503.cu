// task: Generate 128-bit random unique ID for a token (per block, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   token_id: unique identifier for each token [0, gridDim.x*blockDim.x)
// bounds: 0 <= token_id < gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x tokens in total

__device__ unsigned long long xoroshiro128starstar(unsigned long long x, unsigned long long y) {
    return (x ^ y) * 5; // Simple PRNG for demonstration purposes
}

extern "C" __global__ void kernel_entry(int* token_ids, unsigned long long* random_ids) {
    int tid = threadIdx.x;
    unsigned long long seed = token_ids[tid];
    
    // Initialize shared memory
    __shared__ unsigned long long shared_seed[256 / sizeof(unsigned long long)];
    shared_seed[tid] = xoroshiro128starstar(seed, tid);
    __syncthreads();
    
    // Generate unique 128-bit ID for each token
    unsigned long long id0 = shared_seed[tid];
    unsigned long long id1 = xoroshiro128starstar(shared_seed[tid], 1);
    random_ids[tid] = (id0 << 64) | id1; // WAW data race: multiple threads write to the same memory address
}
