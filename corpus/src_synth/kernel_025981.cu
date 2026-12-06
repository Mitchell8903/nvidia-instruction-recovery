// task: Generate random integers for creating a random sample without replacement.
// injection_type: divergent_thread

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(int* out, const int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory with seed values
    __shared__ unsigned int s_seed[32];
    int tid = threadIdx.x % 32;
    s_seed[tid] = static_cast<unsigned int>(idx);
    if (tid < 16) { __syncthreads(); }  // Divergent barrier

    // Apply a simple hash function to generate pseudo-random numbers
    for (int i = 1; i < 32; ++i) {
        s_seed[tid] ^= s_seed[tid - i];
        __syncthreads();
    }

    // Output the random integer
    out[idx] = static_cast<int>(s_seed[tid]);
}
