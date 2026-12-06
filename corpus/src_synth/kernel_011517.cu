// task: Bitwise XOR reduction of 1D `unsigned int` array
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned int xor_reduce(unsigned int *data, long long n) {
    __shared__ unsigned int sdata[256];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? data[i] : 0;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] ^= sdata[tid + s];
        __syncthreads();
    }

    return tid == 0 ? sdata[0] : 0;
}

extern "C" __global__ void kernel_entry(unsigned int *input, unsigned int *output, long long n) {
    *output = xor_reduce(input, n);
}
