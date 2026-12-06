// task: Test if sorted double set A is a superset of sorted double set B.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A (double pointer to set A), B (double pointer to set B), nA (int number of elements in A), nB (int number of elements in B)
// bounds: A and B are sorted, no duplicate elements within each set
// launch: 1D grid with at least nA threads

__device__ bool binary_search(double* arr, int size, double key) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == key)
            return true;
        else if (arr[mid] < key)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return false;
}

extern "C" __global__ void kernel_entry(double* A, double* B, int nA, int nB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nB) {
        // Move the synchronization before the shared memory write
        __syncthreads();
        bool isSuperset = binary_search(A, nA, B[idx]);
        // Assume output is handled externally
    }
}
