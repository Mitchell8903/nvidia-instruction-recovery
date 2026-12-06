// task: Build grid cell start and end indices from sorted particle hash IDs (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   hids: sorted particle hash IDs array
// bounds: hids is not empty, 0 <= hids[i] < N, where N is the total number of particles
// launch: (N + blockDim.x - 1) / blockDim.x

__device__ int binarySearch(int* arr, int target, int left, int right) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return left;
}

extern "C" __global__ void kernel_entry(int* hids, int* start_indices, int* end_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x)
        return;

    int target = hids[idx];
    int left = binarySearch(hids, target - 1, 0, gridDim.x * blockDim.x);
    int right = binarySearch(hids, target, 0, gridDim.x * blockDim.x);

    start_indices[idx] = (left >= idx) ? hids[left] : -1;
    end_indices[idx] = (right <= idx) ? hids[right + 1] : -1; // OOB WRITE

    __syncthreads();
}
