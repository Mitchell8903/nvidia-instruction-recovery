// task: Intersection of two int arrays where one is a very small lookup table.
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - large input array, B - small lookup table, C - output array
// bounds: 0 <= A[i] < B_size for all i in [0, N), 0 <= B[j] < B_size for all j in [0, M)
// launch: N blocks of size 1, M threads per block

__device__ __inline__ int find_index(int val, const int* B, int M) {
    for (int i = 0; i < M; ++i) {
        if (B[i] == val) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int M, int* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int value = A[idx];
        int result_index = find_index(value, B, M);
        if (result_index != -1) {
            C[idx] = 1; // Intersection found
        } else {
            C[idx] = 0; // No intersection
        }
    }
}
