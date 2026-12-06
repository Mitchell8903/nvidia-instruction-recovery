// task: Sort `int` array where elements are indices (0 to N-1) for a scatter operation (permutation sort)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, int lo, int hi, int target) {
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] <= target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int target = arr[idx];
    int pos = binary_search(arr, 0, idx, target);
    arr[pos] = target;  // Removed __syncthreads()
    while (pos < idx) {
        arr[pos] = arr[pos - 1];
        pos--;
    }
}
