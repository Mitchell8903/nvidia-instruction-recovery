// task: Warp-level maximum reduction using `__shfl_xor_sync` for int32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory with bounds check
    if (i < blockDim.x * gridDim.x) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0; // Default value for out-of-bounds elements
    }
    // Removed __syncthreads() here

    // Warp-level maximum reduction using __shfl_xor_sync
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Reduce remaining elements in warp
    for (unsigned int s = 32; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
