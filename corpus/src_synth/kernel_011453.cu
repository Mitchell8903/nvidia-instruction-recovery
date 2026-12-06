// task: Scan (prefix sum) for bitwise AND on `unsigned int` array
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(unsigned int* input, unsigned int* output, int n) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(n)) return;

    __shared__ unsigned int sdata[256];
    sdata[threadIdx.x] = input[tid];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        // Remove the guard that prevents write-after-write
        sdata[threadIdx.x] &= sdata[threadIdx.x - s];
        __syncthreads();
    }

    output[tid] = sdata[0];
}
