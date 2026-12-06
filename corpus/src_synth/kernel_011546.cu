// task: Reduction to check if an array is sorted (boolean result)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ bool compare(int a, int b) {
    return a > b;
}

extern "C" __global__ void kernel_entry(const int* arr, int n, bool* result) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    sdata[tid] = compare(arr[i], arr[i + 1]); // OOB read here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] |= sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = sdata[0];
    }
}
