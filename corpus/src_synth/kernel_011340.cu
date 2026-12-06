// task: Sum reduction of 1D float array
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < size) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // Boundary condition
    }
    __syncthreads();

    // Perform reduction within the block
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // OOB read here
        }
        __syncthreads();
    }

    // Reduce the last 32 elements using a warp reduction
    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset) {
                sdata[tid] += sdata[tid + offset];
            }
        }
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
