// task: Cooperative group `cg::thread_block` for block-wide reductions (float).
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#define REDUCTION_SIZE 256

__device__ float reduceBlock(cooperative_groups::thread_group block, float value) {
    __shared__ float shared[REDUCTION_SIZE];
    
    // Load data to shared memory
    unsigned int tid = threadIdx.x;
    if (tid < blockDim.x) {
        shared[tid] = value;
    }
    __syncthreads();
    
    // Perform reduction within block
    for (unsigned s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Reduce last 32 elements in inclusive scan
    if (tid < 32) {
        for (unsigned s = 16; s > 0; s >>= 1) {
            shared[tid] += shared[tid + s];
        }
    }
    __syncthreads();

    // Write result to global memory or return
    if (tid == 0) {
        return shared[0];
    }
    return -1.0f;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int numElements) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds
    if (tid >= numElements) {
        return;
    }
    
    // Perform reduction within block
    cooperative_groups::thread_group block = cooperative_groups::this_thread_block();
    float reducedValue = reduceBlock(block, input[tid]);
    
    // Write result to output array
    unsigned int outputIndex = blockIdx.x * blockDim.x / 2;
    if (threadIdx.x == 0) {
        output[outputIndex] = reducedValue; // Vulnerable line
    }
}
