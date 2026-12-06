// task: Sort `float` array by sign and then absolute value using a two-pass partitioning sort
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* arr - input/output array to be sorted
// bounds: arr is not empty, size >= 1
// launch: grid-stride loop with block size of 256

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // First pass: partition into negative and non-negative
    while (true) {
        if (idx < n && arr[idx] < 0) {
            swap(arr[idx], arr[n - 1]);
            --n;
        } else {
            break;
        }
    }

    // Second pass: sort by absolute value within each partition
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        __syncthreads();
        int j = idx + stride;
        if (j < n && fabs(arr[idx]) > fabs(arr[j])) {
            swap(arr[idx], arr[j]);
        }
    }

    // Ensure shared memory is not accessed after this point
    // Removed the synchronization barrier here to introduce a race condition
}
