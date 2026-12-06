// task: Find `k`-th largest `float` element, partitioned by blocks
// injection_type: safe

#include <cuda_runtime.h>

#define BSIZE 32

__device__ float selectKth(float a[], int n, int k) {
    __shared__ float sdata[BSIZE];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) sdata[tid] = a[i];
    else sdata[tid] = -INFINITY;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* a, float* result, int n, int k) {
    *result = selectKth(a, n, k - 1);
}
