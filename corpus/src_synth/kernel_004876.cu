// task: Binary search `float` array using cooperative groups for load balancing
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   d_data: input float array, d_result: output int index, target: float target value to find
// bounds: gridDim.x * blockDim.x must be greater than or equal to the size of d_data
// launch: any grid and block configuration that meets the above bound requirement

extern "C" __global__ void kernel_entry(const float* d_data, int* d_result, float target) {
    cooperative_groups::thread_block block = cooperative_groups::this_thread_block();
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        __shared__ float shared_data[256];
        shared_data[threadIdx.x] = d_data[idx];
        __syncthreads();

        int left = 0, right = blockDim.x - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (shared_data[mid] == target) {
                *d_result = idx + mid; // Vulnerable line: out-of-bounds write
                return;
            } else if (shared_data[mid] < target) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        *d_result = -1;
    }
}
