// task: Interpolation search `int` array for lower bound
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input array to search, n - number of elements in arr, target - value to find
// bounds: arr is sorted, n > 0
// launch: grid-stride loop over elements

__device__ int interpolate(int* arr, int n, int target) {
    if (n == 0) return -1;

    int low = 0;
    int high = n - 1;

    while (low <= high && target >= arr[low] && target <= arr[high]) {
        if (low == high) {
            if (arr[low] == target) return low;
            return -1;
        }

        long long pos = low + ((double)(target - arr[low])) * (high - low) / (arr[high] - arr[low]);

        if (pos < 0 || pos >= n) return -1;

        if (arr[pos] == target) return pos;
        else if (arr[pos] < target) low = pos + 1;
        else high = pos - 1;
    }

    return -1;
}

extern "C" __global__ void kernel_entry(int* arr, int n, int target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        result[idx] = interpolate(arr, n, target);
    }
}
