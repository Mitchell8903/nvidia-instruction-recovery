// task: Difference of two sorted half arrays (A \ B), outputting to global memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int binarySearch(int* arr, int size, int target) {
    int low = 0, high = size - 1;
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            low = mid + 1;
        else
            high = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* A, int n, int* B, int m, int* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    if (binarySearch(B, m, A[idx]) == -1) {
        atomicExch(&out[idx], A[idx]); // Injected WAW race by using atomicExch instead of plain write
    } else {
        out[idx] = INT_MIN; // Indicate element is in B
    }
}
