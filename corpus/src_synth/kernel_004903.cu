// task: Exponential search `float` array for exact match
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array; n - number of elements; x - target value to find
// bounds: arr must be a valid pointer, n >= 1, x is within the range of float
// launch: grid-stride loop with dynamic shared memory for thread count

__device__ int binary_search(float* arr, int start, int end, float x) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == x) return mid;
        else if (arr[mid] < x) start = mid + 1;
        else end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* arr, int n, float x, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform exponential search
    int i = 1;
    while (i < n && arr[i] < x) i *= 2;

    // Binary search in the found range
    result[idx] = binary_search(arr, max(0, i / 2), min(i, n - 1), x);
}
