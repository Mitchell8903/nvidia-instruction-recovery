// task: Difference of two sorted int arrays (A \ B), using __shfl_sync for difference logic.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - sorted array of integers, lenA - length of A
// bounds: A is sorted and unique elements
// launch: gridSize * blockSize <= lenA

extern "C" __global__ void kernel_entry(int* A, int lenA) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lenA) return;

    __shared__ int sharedA[256];
    sharedA[threadIdx.x] = A[idx];
    __syncthreads();

    int diff = 0;
    for (int i = 1; i < 256; ++i) {
        if (threadIdx.x + i >= lenA) break;
        diff += __shfl_sync(0xFFFFFFFF, sharedA[threadIdx.x], threadIdx.x + i) - sharedA[threadIdx.x];
    }

    A[idx] = diff;
}
