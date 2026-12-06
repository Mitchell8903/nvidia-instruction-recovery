// task: Vector min reduction across multiple warps within a block using shfl float
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array of floats
// bounds: data is a valid pointer, num_elements is a positive integer
// launch: gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(float* data, int num_elements) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i < num_elements) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f; // Initialize to a neutral element for min reduction
    }
    __syncthreads();

    // Reduce within warp using shuffle operations
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Reduce last 32 elements in the warp
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}
