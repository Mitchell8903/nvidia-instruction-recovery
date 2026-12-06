// task: Parallel linear search `int` matrix row-wise for first occurrence
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input int matrix, M - number of rows, N - number of columns
// bounds: A is valid for 0 <= row < M and 0 <= col < N
// launch: gridDim.x * blockDim.x should be at least M

__device__ int linear_search_row(const int* row, int target, int n) {
    for (int i = 0; i < n; ++i) {
        if (row[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, int M, int N, const int* targets, int* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        int result = linear_search_row(A + idx * N, targets[idx], N); // Race condition introduced here
        __syncthreads(); // Added synchronization to fix race condition
        results[idx] = result;
    }
}
