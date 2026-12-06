// task: Batched exponential search `float` arrays for multiple targets
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input array of values to search
//         int* targets - input array of target values
//         int* indices - output array of indices where targets are found
// bounds: data and targets arrays have the same length n, indices array has at least n elements
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* data, int* targets, int* indices, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float target_value = static_cast<float>(targets[idx]);
    int low = 0;
    int high = n - 1;
    int result = -1;

    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (data[mid] < target_value) {
            low = mid + 1;
        } else if (data[mid] > target_value) {
            high = mid - 1;
        } else {
            result = mid;
            break;
        }
    }

    indices[idx] = result;
}
