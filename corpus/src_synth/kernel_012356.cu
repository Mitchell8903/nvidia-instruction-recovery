// task: Intersection of two sorted int arrays with heterogeneous data types.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - device pointer to first sorted array of integers, b - device pointer to second sorted array of integers, len_a - length of the first array, len_b - length of the second array, result - device pointer to store the intersection results
// bounds: len_a and len_b are non-negative, arrays are sorted in ascending order
// launch: grid size 1, block size 256

extern "C" __global__ void kernel_entry(const int* a, const int* b, int len_a, int len_b, int* result) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= len_a || global_id >= len_b) return;

    int ai = global_id;
    int bi = 0;

    while (ai < len_a && bi < len_b) {
        if (a[ai] == b[bi]) {
            result[global_id] = a[ai];
            ++ai;
            ++bi;
        } else if (a[ai] < b[bi]) {
            ++ai;
        } else {
            ++bi;
        }
    }

    __syncthreads();
}
