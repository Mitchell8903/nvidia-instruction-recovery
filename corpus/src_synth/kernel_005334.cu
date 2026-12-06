// task: MD5 hash for a fixed-size 128-byte message per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input) {
    // Initialize shared memory
    __shared__ char smem[128];
    
    // Thread index
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    // Bounds check for global memory access
    if (tid < gridDim.x * blockDim.x) {
        // Copy data to shared memory
        if (tid < 128) {
            smem[tid] = input[tid];
        }
        
        __syncthreads();
        
        // MD5 hash computation goes here
        // For simplicity, we'll just copy the data back in this example
        
        // Bounds check for global memory access
        if (tid < 128) {
            input[tid + 1] = smem[tid];  // Out-of-bounds write
        }
    }
}
