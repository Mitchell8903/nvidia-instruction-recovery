// task: Sort `int` array using Block-Radix sorting algorithm with bitonic merges
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input/output array of integers
// bounds: arr has at least 2^k elements for some integer k
// launch: grid stride, block size must be power of 2 and <= 512

__device__ void bitonicMerge(int* arr, int lo, int cnt, int dir) {
    for (int s = 2; s <= cnt; s <<= 1) {
        for (int i = lo; i < lo + cnt; i += s) {
            int j = i + s / 2;
            if ((dir == 0 && arr[i] > arr[j]) || (dir == 1 && arr[i] < arr[j])) {
                int temp = arr[i];
                arr[i] = arr[j];
                arr[j] = temp;
            }
        }
    }
}

__device__ void bitonicSort(int* arr, int lo, int cnt) {
    if (cnt <= 1)
        return;
    bitonicSort(arr, lo, cnt / 2);
    bitonicSort(arr, lo + cnt / 2, cnt / 2);
    bitonicMerge(arr, lo, cnt, 0);
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        bitonicSort(&arr[idx], 0, n); // Out-of-bounds read here
}
