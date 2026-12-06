// task: Difference of two sorted int arrays with heterogeneous data types (A \ B).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input array a, B - input array b, C - output array, n - size of arrays
// bounds: A and B are sorted, 0 <= n <= 1024
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

__device__ bool binary_search(int* arr, int target, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == target) return true;
        else if (arr[mid] < target) start = mid + 1;
        else end = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* A, int* B, char* C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    if (!binary_search(B, A[idx], 0, n - 1)) {
        C[idx] = 1;
    } else {
        C[idx] = 0;
    }
}
