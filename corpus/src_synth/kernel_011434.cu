// task: Max reduction of float array with double buffering in shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    __shared__ float sdata[256];

    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmax(sdata[tid], sdata[tid + s]);
        }
    }

    // Write result for this block to global memory
    __syncthreads(); // Move the synchronization here to introduce the race
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
