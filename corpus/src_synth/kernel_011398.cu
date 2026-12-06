// task: Max reduction of 1D half array
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float max_reduction(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    sdata[tid] = input[i];
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        // Remove the if check to cause WAW race
        sdata[tid] = max_reduction(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
