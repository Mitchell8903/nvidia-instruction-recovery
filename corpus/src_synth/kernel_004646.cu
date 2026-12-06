// task: Sort `float` array where elements are scattered to global memory (sparse sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input float array
// bounds: n > 0, arr is allocated and accessible on device with at least n elements
// launch: 1 block, n threads per block

__device__ void swap(float &a, float &b) {
    float t = a;
    a = b;
    b = t;
}

extern "C" __global__ void kernel_entry(float *arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return; // Bounds check

    for (int i = idx; i < n - 1; ++i) {
        if (arr[i] > arr[i + 1]) {
            swap(arr[i], arr[i + 1]);
        }
    }
}
