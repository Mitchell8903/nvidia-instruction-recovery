// task: Reduction to find the min value and second min value in a 1D int array
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr - input array, n - size of the array
// bounds: 0 <= n <= max integer value
// launch: grid stride loop with shared memory reduction

__device__ int min2(int a, int b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int* result) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    sdata[tid] = arr[i];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = min2(sdata[tid], sdata[tid + s]);
        __syncthreads();
    }

    if (tid == 0) result[blockIdx.x] = sdata[0];
}
