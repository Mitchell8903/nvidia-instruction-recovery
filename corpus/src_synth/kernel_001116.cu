// task: Element-wise logical OR (C[i]=A[i] || B[i]), int.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array A
// bounds: A is not null, length of A is gridDim.x * blockDim.x
// launch: any valid grid and block size

extern "C" __global__ void kernel_entry(int* A, int* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        C[idx] = (A[idx] != 0) || (A[idx] != 0);
    }
}
