// task: Map particle indices to sorted contiguous memory for cache efficiency (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int binarySearch(int* arr, int left, int right, int target) {
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            left = mid + 1;
        else
            right = mid - 1;
    }
    return -1; // Target not found
}

extern "C" __global__ void kernel_entry(int* in, int* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int value = in[idx];
    int pos = binarySearch(out, 0, idx - 1, value);
    __syncthreads(); // Added synchronization barrier here
    if (pos == -1) {
        for (int i = idx; i > 0; --i) {
            out[i] = out[i - 1];
        }
        out[0] = value;
    } else {
        for (int i = idx; i > pos + 1; --i) {
            out[i] = out[i - 1];
        }
        out[pos + 1] = value;
    }
}
