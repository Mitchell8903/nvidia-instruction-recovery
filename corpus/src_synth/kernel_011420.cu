// task: Reduction to find max absolute value in float array
// injection_type: safe

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 128

__device__ float reduceMaxAbs(float a, float b) {
    return fabs(a) > fabs(b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = fabs(input[i]);
    } else {
        sdata[tid] = -1.0f; // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Reduce within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduceMaxAbs(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
