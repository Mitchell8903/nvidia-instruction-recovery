// task: Search `int` array for first odd number
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    
    // Initialize shared memory
    __shared__ int s_value;
    if (gid < n) {
        s_value = input[gid];
    } else {
        s_value = -1; // Sentinel value for out-of-bounds access
    }
    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier

    // Perform grid-stride loop to find the first odd number
    if (s_value % 2 != 0) {
        *output = gid;
        return;
    }

    __syncthreads();
}

__device__ bool is_odd(int value) {
    return value % 2 != 0;
}
