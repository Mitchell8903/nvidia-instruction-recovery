// task: Binary search `float` array to find insertion point
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* arr, float val, int size, int* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int left = 0, right = size - 1;
    while (left <= right) {
        const int mid = (left + right) / 2;
        if (arr[mid] < val) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    out[idx + 1] = left; // Injected OOB write
}
