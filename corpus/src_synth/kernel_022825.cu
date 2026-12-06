// task: Initialize pBest positions (float) using a scatter-gather operation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src[0]: float* - input data array
//         dst[0]: float* - output array for pBest positions
//         indices[0]: int* - index array mapping src to dst
//         n: int - number of elements to process
// bounds: 0 <= indices[i] < n for all i, 0 <= n <= INT_MAX
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* __restrict__ src, float* __restrict__ dst, int* __restrict__ indices, int n) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < n) {
        int index = indices[globalIdx];
        if (index >= 0 && index < n) {
            dst[index] = src[globalIdx];
        }
    }
}
