// task: Block-level merge sort using shared memory for sub-arrays (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array to be sorted, N - number of elements in A
// bounds: N must be a power of 2 and greater than or equal to 16
// launch: blockDim.x must be a power of 2 and less than or equal to 32

__device__ void merge(int* A, int* B, int L, int M, int R) {
    for (int i = L; i <= R; ++i)
        B[i] = A[i];
    
    int i = L, j = M + 1;
    for (int k = L; k <= R; ++k) {
        if (i > M) A[k] = B[j++];
        else if (j > R) A[k] = B[i++];
        else if (B[i] < B[j]) A[k] = B[i++];
        else A[k] = B[j++];
    }
}

__device__ void mergeSort(int* A, int* B, int L, int R) {
    if (L < R) {
        int M = (L + R) / 2;
        mergeSort(A, B, L, M);
        mergeSort(A, B, M + 1, R); // Change to M + 1
        merge(A, B, L, M, R);
    }
}

extern "C" __global__ void kernel_entry(int* A, int N, int* B) {
    if (blockIdx.x * blockDim.x + threadIdx.x < N) {
        mergeSort(A + blockIdx.x * blockDim.x, B + blockIdx.x * blockDim.x, 0, blockDim.x - 1);
    }
}
