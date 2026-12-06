// task: Binary search `float` array using texture memory for input
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float target, int* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    const int n = gridDim.x * blockDim.x;
    
    if (gid >= n) {
        return;
    }

    __shared__ float s_input[256];
    s_input[tid] = input[gid];
    // Removed __syncthreads() to introduce raw data race

    int left = 0, right = n - 1;
    while (left <= right) {
        int mid = (left + right) / 2;
        if (s_input[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    if (gid == 0 && left < n && s_input[left] == target) {
        *result = left;
    } else {
        *result = -1;
    }
}
