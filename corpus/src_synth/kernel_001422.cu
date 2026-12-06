// task: Cooperative group-level scan for prefix sum across a block (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, output: output array, size: number of elements in the array
// bounds: size <= blockDim.x
// launch: gridDim.x = 1, blockDim.x must be power of 2 and >= size

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // Load data into shared memory
    __shared__ float sdata[1024];
    if (tid < size) {
        sdata[tid] = input[tid + bid * blockDim.x];
    }
    __syncthreads();

    // Prefix sum in shared memory
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            sdata[tid] += sdata[tid - s];
        }
        __syncthreads();
    }

    // Write result to output array
    // WAW data race: multiple threads write to the same memory address without coordination
    output[tid + bid * blockDim.x] = sdata[tid];  // Removed atomicAdd and if (tid == 0)
}
