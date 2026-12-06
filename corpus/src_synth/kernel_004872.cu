// task: Parallel binary search for `float` target in block-local sorted segments
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr: input array; target: search value; n: number of elements; tid: thread ID; segStart: start index of segment; segEnd: end index of segment
// bounds: arr is sorted, 0 <= segStart <= segEnd < n, tid < blockDim.x
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

__device__ int binarySearch(float* arr, float target, int tid, int segStart, int segEnd) {
    while (segStart <= segEnd) {
        int mid = segStart + (segEnd - segStart) / 2;
        if (arr[mid] == target) return mid;
        else if (arr[mid] < target) segStart = mid + 1;
        else segEnd = mid - 1;
    }
    return -1; // Target not found
}

extern "C" __global__ void kernel_entry(float* arr, float* results, int n, int tid) {
    int segSize = (n / gridDim.x);
    int segStart = tid * segSize;
    int segEnd = (tid == gridDim.x - 1) ? n - 1 : segStart + segSize - 1;

    if (segStart > segEnd) return; // Empty segment

    int index = binarySearch(arr, arr[tid], tid, segStart, segEnd);
    results[tid] = index;
}
