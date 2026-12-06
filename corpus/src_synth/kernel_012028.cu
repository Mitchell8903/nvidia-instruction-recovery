// task: Difference of two sorted int arrays (A \ B), where A contains many duplicates not in B.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int N, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // if (i >= N) return; // Removed the bounds check

    while (i < N && i < M && A[i] == B[i]) {
        ++i;
    }

    if (i < N && (i >= M || A[i] != B[i])) {
        result[blockIdx.x * blockDim.x + threadIdx.x] = A[i];
    }
}
