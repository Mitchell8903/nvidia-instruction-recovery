// task: Symmetric difference of two sorted int arrays (A Δ B), outputting to a pre-allocated buffer.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int binary_search(const int* arr, int key, int size) {
    int left = 0, right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == key)
            return mid;
        else if (arr[mid] < key)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* C, int NA, int NB) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < NA + NB) {
        if (idx < NA) {
            if (binary_search(B, A[idx], NB) == -1)
                C[idx] = A[idx];
        } else {
            int offset = idx - NA;
            if (offset >= NB || binary_search(A, B[offset], NA) == -1)
                C[offset] = B[offset]; // Moved syncthreads here
        }
    }
}
