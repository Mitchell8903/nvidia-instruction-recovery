// task: Binary search `int` array for first element greater than target
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_array: input array, n: size of array, target: search value
// bounds: 0 <= n <= 1024 * 1024, -32768 <= d_array[i] <= 32767, -32768 <= target <= 32767
// launch: grid size 1, block size N where 1 <= N <= 1024

extern "C" __global__ void kernel_entry(int* d_array, int n, int target) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int left = idx, right = n - 1;
    while (left < right) {
        int mid = (left + right) / 2;
        if (d_array[mid] <= target) {
            __syncthreads(); // Remove this barrier
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    d_array[idx] = (left == n || d_array[left] <= target) ? -1 : left;
}
