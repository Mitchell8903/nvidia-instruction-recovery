// task: Calculate the average of N observations (float, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: input array of observations
// bounds: N > 0, x is a valid pointer to N elements
// launch: one block with N threads

extern "C" __global__ void kernel_entry(const float* x, int N, float* avg) {
    extern __shared__ float sdata[];

    // Load data into shared memory
    long long tid = threadIdx.x;
    if (tid < N) {
        sdata[tid] = x[tid];
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        avg[blockIdx.x] = sdata[0];
    }
}
