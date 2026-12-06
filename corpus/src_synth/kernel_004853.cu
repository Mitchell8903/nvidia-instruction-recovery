// task: Binary search `float` array for lower bound
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* arr, float target, int size, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = blockDim.x * gridDim.x;

    // Shared memory for the binary search result
    __shared__ bool shared_result[1];

    // Initialize shared memory to false
    if (tid == 0) {
        shared_result[0] = false;
    }
    __syncthreads();

    int low = 0;
    int high = size - 1;

    while (low <= high) {
        int mid = low + (high - low) / 2;

        if (mid < 0 || mid >= size) {
            // Bounds check for mid
            break;
        }

        float val = arr[mid];
        if (val == target) {
            shared_result[0] = true;
            break;
        } else if (val < target) {
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }

    __syncthreads();

    // Write result to global memory
    if (tid == 0) {
        *result = shared_result[0];
    }
}
