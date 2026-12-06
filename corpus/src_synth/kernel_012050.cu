// task: Deduplicate a sorted int array, keeping only the first occurrence.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int find_unique_index(const int* arr, long long size, long long idx) {
    for (long long i = idx + 1; i < size; ++i) {
        if (arr[i] != arr[idx]) {
            return i;
        }
    }
    return size;
}

extern "C" __global__ void kernel_entry(int* arr, int* out, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    if (idx == 0 || arr[idx] != arr[idx - 1]) {
        out[blockIdx.x * blockDim.x + threadIdx.x] = arr[idx];
    } else {
        long long unique_idx = find_unique_index(arr, n, idx);
        if (unique_idx < n) {
            out[blockIdx.x * blockDim.x + threadIdx.x] = arr[unique_idx];
        }
    }
}
