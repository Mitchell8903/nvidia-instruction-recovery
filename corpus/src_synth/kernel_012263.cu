// task: Difference of two sorted int arrays (A \ B), outputting indices of elements unique to A.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - Pointer to the first array
//         B - Pointer to the second array
//         n - Length of array A
//         m - Length of array B
// bounds: 0 <= n, 0 <= m
// launch: Grid stride loop with bounds checking

__device__ int find_index(int* arr, int size, int value) {
    for (int i = 0; i < size; ++i) {
        if (arr[i] == value) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int n, int m, int* output, int* output_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int value = A[idx];
    if (find_index(B, m, value) == -1) {
        output[*output_size] = idx;  // Non-atomic write instead of atomicAdd
        ++(*output_size);  // Non-atomic write instead of atomicAdd
    }
}
