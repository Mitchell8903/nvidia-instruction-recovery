// task: Min reduction of int array using `__reduce_sync` with `min` operator
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    // Thread ID within the block
    int tid = threadIdx.x;
    // Number of threads per block
    int num_threads = blockDim.x;
    
    // Load data into shared memory
    extern __shared__ int sdata[];
    sdata[tid] = input[tid + blockIdx.x * blockDim.x];
    // Removed the syncthreads here to introduce WAR data race
    // __syncthreads();
    
    // Perform reduction in shared memory
    for (int s = num_threads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    
    // Write result for this block to global memory
    output[blockIdx.x] = sdata[0];
}
