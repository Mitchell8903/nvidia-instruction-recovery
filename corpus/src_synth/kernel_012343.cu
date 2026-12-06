// task: Intersection of two sorted int arrays where one input is read-only from constant memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int findIntersection(int* A, const int* B, int i, int N, int M) {
    int j = 0;
    while (i >= 0 && j < M) {
        if (A[i] == B[j]) {
            return A[i];
        } else if (A[i] > B[j]) {
            --i;
        } else {
            ++j;
        }
    }
    return -1; // No intersection found
}

extern "C" __global__ void kernel_entry(int* A, const int* B, int N, int M, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int temp = findIntersection(A + idx, B, N - 1, N, M);
        __syncthreads(); // Add a synchronization barrier here
        result[idx] = temp; // Swap the read and write order
    }
}
