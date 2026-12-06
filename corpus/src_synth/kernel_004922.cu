// task: Batched interpolation search `int` arrays for multiple targets
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input int array to be searched, n: size of the array, target: target int values to find indices, num_targets: number of target values
// bounds: data must be sorted in ascending order, 0 <= n, 0 <= num_targets
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x > 0

__device__ int interpolationSearch(int* data, int n, int target) {
    int low = 0;
    int high = n - 1;

    while (low <= high && target >= data[low] && target <= data[high]) {
        if (low == high) {
            return low;
        }

        long long pos = low + ((double)(target - data[low]) / (data[high] - data[low])) * (high - low);

        if (pos < 0 || pos >= n) {
            break;
        }

        if (data[pos] == target) {
            return pos;
        } else if (data[pos] < target) {
            low = pos + 1;
        } else {
            high = pos - 1;
        }
    }

    return -1; // Target not found
}

extern "C" __global__ void kernel_entry(int* data, int n, int* targets, int num_targets, int* results) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < num_targets) {
        int target = targets[tid];
        int result = interpolationSearch(data, n, target);
        // Remove __syncthreads() here to introduce a race
        results[tid] = result;
    }
}
