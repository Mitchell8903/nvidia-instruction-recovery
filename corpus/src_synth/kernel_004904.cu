// task: Exponential search `int` array for lower bound
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - sorted int array, len - length of array, target - int to find lower bound for
// bounds: 1 <= len <= 2^31-1, arr[0] <= arr[len-1], arr is sorted in ascending order
// launch: grid stride loop over elements

extern "C" __global__ void kernel_entry(const int* arr, const int& len, const int& target, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int lo = 0;
    int hi = min(2 * idx, len - 1);
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] < target) {
            lo = mid + 1; // Replace atomicAdd with plain non-atomic write
        } else {
            hi = mid;
        }
    }

    result[idx] = arr[lo];
}
