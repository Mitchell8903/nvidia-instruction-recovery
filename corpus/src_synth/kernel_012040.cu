// task: Deduplicate a sorted int array in-place.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, long long left, long long right, int target) {
    while (left < right) {
        long long mid = left + (right - left) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid;
    }
    return left;
}

extern "C" __global__ void kernel_entry(int* arr, long long n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1)
        return;

    int current = arr[idx];
    int next = arr[idx + 1];

    if (current == next) {
        int insert_pos = binary_search(arr, idx + 2, n - 1, current);
        if (insert_pos < n && arr[insert_pos] == current) {
            for (long long i = insert_pos; i > idx + 1; --i)
                arr[i] = arr[i - 1];
            arr[idx + 1] = current;
        }
    }

    // Removed the __syncthreads() to introduce the WAR race
}
