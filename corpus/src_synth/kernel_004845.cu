// task: Binary search `int` array for exact match
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int size, int target, bool* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int left = 0;
    int right = size; // Change from size - 1 to size
    bool found = false;

    while (!found && left <= right) {
        const int mid = (left + right) / 2;
        if (data[mid] == target) {
            found = true;
        } else if (data[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    __shared__ bool shared_result[1];
    shared_result[0] = found; // Read out-of-bounds here
    __syncthreads();

    if (threadIdx.x == 0) {
        result[blockIdx.x] = shared_result[0];
    }
}
