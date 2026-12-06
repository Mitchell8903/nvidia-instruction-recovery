// task: Binary search `int8_t` array for exact match
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int8_t* arr, int n, int8_t target, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int left = 0;
    int right = n - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        __syncthreads(); // Missing synchronization barrier
        if (arr[mid] == target) {
            *result = tid;
            return;
        } else if (arr[mid] < target) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    *result = -1; // Not found
}
