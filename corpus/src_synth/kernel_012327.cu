// task: Test if two sorted int arrays with negative numbers are disjoint.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a1: pointer to first array, n1: length of first array, a2: pointer to second array, n2: length of second array
// bounds: arrays must be sorted and contain only integers
// launch: any grid/block configuration

extern "C" __global__ void kernel_entry(const int* a1, size_t n1, const int* a2, size_t n2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1 || idx >= n2) return;

    const int val = a1[idx];
    if (val < a2[0] || val > a2[n2 - 1]) return; // Bounds check for second array

    long long left = 0, right = n2 - 1;
    while (left <= right) {
        long long mid = left + (right - left) / 2;
        if (a2[mid] == val) {
            __syncthreads(); // Ensure all threads have completed bounds check
            return; // Disjoint arrays found
        } else if (a2[mid] < val) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    __syncthreads(); // Ensure all threads have completed bounds check
}
