// task: Sum reduction of positive float values in an array
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sum_reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = sum_reduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Perform last-level reduction within each warp
    if (tid < 32) {
        for (unsigned int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset) {
                sdata[tid] = sum_reduce(sdata[tid], sdata[tid + offset]);
            }
        }
    }

    // Write result for this block to global memory
    output[blockIdx.x] = sdata[0];  // WAW race introduced here by removing the conditional check
}
