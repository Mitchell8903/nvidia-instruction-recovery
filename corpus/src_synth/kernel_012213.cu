// task: Intersection of two sorted int arrays, ignoring sentinel values.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (input array 1), b (input array 2), n (size of both arrays)
// bounds: a and b must be sorted, no sentinel value in either array
// launch: grid stride loop with block size = 256

__device__ int binary_search(const int* arr, int target, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            start = mid + 1;
        else
            end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* a, int* b, int n, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    if (binary_search(b, a[idx], 0, n - 1) != -1) {
        // WAW race: non-atomic write instead of atomicAdd
        result[0] = a[idx];
    } else {
        // WAW race: non-atomic write instead of atomicExch
        result[0] = -1; // or some sentinel value indicating no intersection
    }
}
