// task: Test if two sorted int arrays contain the same elements (order independent).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1 - first sorted array, a2 - second sorted array, n1 - size of a1, n2 - size of a2
// bounds: a1 and a2 are sorted arrays, 0 <= n1, n2 <= 2^31-1
// launch: at least (n1 + n2) threads

__device__ int binarySearch(int* arr, int key, int start, int end) {
    while (start <= end) {
        int mid = start + (end - start) / 2;
        if (arr[mid] == key) return mid;
        else if (arr[mid] < key) start = mid + 1;
        else end = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* a1, int* a2, int n1, int n2, char* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n1 + n2) {
        int key = idx < n1 ? a1[idx] : a2[idx - n1];
        bool present = binarySearch(idx < n1 ? a2 : a1, key, 0, idx < n1 ? n2 - 1 : n1 - 1) != -1;
        if (idx == 0) {
            result[0] = present ? 'Y' : 'N';
        } else {
            if (present != result[idx - 1]) {
                result[0] = 'N';
                return;
            }
        }
    }
}
