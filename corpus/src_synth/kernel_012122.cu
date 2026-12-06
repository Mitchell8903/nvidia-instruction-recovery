// task: Test if sorted int sets A and B are disjoint.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to sorted set A of n elements
// bounds: A must be non-empty and sorted
// launch: Any valid grid/block size

__device__ bool binarySearch(int* arr, int low, int high, int target) {
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == target)
            return true;
        else if (arr[mid] < target)
            low = mid + 1;
        else
            high = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    if (binarySearch(A, 0, n-1, A[idx])) {
        // Found duplicate
        A[0] = idx; // Injected WAW race here
    }
}
