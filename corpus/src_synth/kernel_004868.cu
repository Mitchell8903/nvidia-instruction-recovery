// task: Binary search `float` array with `__ldg` for L2 cache hint
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr (input float array), key (target value to search for), result (output index or -1 if not found)
// bounds: arr must be non-empty, key is a valid float, result pointer is valid and can be modified by the kernel
// launch: any positive grid/block size

__device__ int binary_search(float* arr, float key, int left, int right) {
    while (left < right) {
        int mid = left + (right - left) / 2;
        float mid_val = __ldg(&arr[mid]);
        if (mid_val == key) {
            return mid;
        } else if (mid_val < key) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* arr, float key, int* result, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        atomicExch(result, binary_search(arr, key, 0, size));
    }
}
