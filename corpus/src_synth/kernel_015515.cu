// task: Calculate global maximum of `double` surface air temperature using warp-level reduction (`__shfl_sync`).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T *data - input array of doubles
// bounds: data must be a valid pointer with at least N elements
// launch: grid size and block size must be such that block.x * blockDim.x is a multiple of 32

extern "C" __global__ void kernel_entry(double *data, int N) {
    __shared__ double shared[32];
    
    // Load data into shared memory
    int tid = threadIdx.x;
    long long global_idx = (blockIdx.x * blockDim.x + tid) * 32;
    for (int i = 0; i < 32 && global_idx + i < N; ++i) {
        shared[i] = data[global_idx + i];
    }
    __syncthreads();
    
    // Warp-level reduction
    if (tid % 2 == 0) {  // Divergent branch based on threadIdx.x
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] = max(shared[tid], shared[tid + s]);
            }
            __syncthreads();
        }
    }
    
    // Write result to global memory
    if (tid == 0) {
        data[blockIdx.x * blockDim.x] = shared[0];
    }
}
