// task: Sum reduction of 1D int array
// injection_type: safe

#include <cuda_runtime.h>

__device__ int sum_reduce(int a, int b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(int *in, int *out, int n) {
    extern __shared__ int sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (i >= n) return;

    sdata[tid] = in[i];
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = sum_reduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) out[blockIdx.x] = sdata[0];
}
