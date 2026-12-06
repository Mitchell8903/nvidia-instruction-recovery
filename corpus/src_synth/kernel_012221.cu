// task: Difference of two sorted int arrays (A \ B), writing results to device memory with cache hints.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array 1, B - input array 2, N - length of A, M - length of B, C - output array
// bounds: A and B must be sorted, N and M are non-negative
// launch: grid stride loop with dynamic extent based on N and M

__device__ int binary_search(int* arr, int val, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == val) return mid;
        else if (arr[mid] < val) start = mid + 1;
        else end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int N, int M, int* C, char hint) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int pos = binary_search(B, A[idx], 0, M); // Out-of-bounds read: M -> M + 1
        if (pos == -1) {
            C[idx] = A[idx];
            __syncthreads();
        }
    }
}
