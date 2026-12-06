// task: General: Find minimum float value across a thread block
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input float array, n: number of elements in the array
// bounds: none
// launch: grid stride loop, thread block size must be 1 or greater

__device__ __forceinline__ float min_block(float a, float b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    extern __shared__ float sdata[];
    const long long tid = threadIdx.x;

    if (tid >= n) return;

    // Load shared memory
    sdata[tid] = data[tid];
    // __syncthreads();  // Removed synchronization barrier

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min_block(sdata[tid], sdata[tid + s]);
        }
    }

    __syncthreads();  // Synchronization barrier moved to here

    // Write result for this block to global memory
    if (tid == 0) data[blockIdx.x] = sdata[0];
}
