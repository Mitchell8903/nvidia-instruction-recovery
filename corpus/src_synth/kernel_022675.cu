// task: Perform gBest reduction (float) within a single block using shared memory and `__syncthreads()`.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    // args:   input - pointer to input array of floats, output - pointer to output array of floats, n - number of elements in input array
    // bounds: 0 <= i < n for all valid input indices i
    // launch: block size must be a power of two

    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = tid + bid * blockDim.x;

    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // Initialize with a neutral element for reduction
    }

    // Removed __syncthreads() here

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
