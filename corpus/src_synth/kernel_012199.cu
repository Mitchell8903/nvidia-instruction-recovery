// task: Union of two `int8` arrays (char), maintaining sorted order.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* a, const char* b, int* result, int n, int m) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n + m) return;

    int i = 0, j = 0;
    while (i < n && j < m) {
        if (a[i] <= b[j]) {
            result[idx] = a[i]; // Non-atomic write
            ++i;
        } else {
            result[idx] = b[j]; // Non-atomic write
            ++j;
        }
        __syncthreads();
    }

    while (i < n) {
        result[idx] = a[i]; // Non-atomic write
        ++i;
        __syncthreads();
    }

    while (j < m) {
        result[idx] = b[j]; // Non-atomic write
        ++j;
        __syncthreads();
    }
}
