// task: Search for first `int` element in `A` also present in sorted `B`
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int binarySearch(int key, const int* B, int lo, int hi) {
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (B[mid] == key) return mid;
        else if (B[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, int sizeA, int sizeB, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sizeA) return;

    int key = A[idx];
    int pos = binarySearch(key, B, 0, sizeB - 1);

    __shared__ int sharedResult[256];
    // Removed the conditional guard
    sharedResult[threadIdx.x] = pos == -1 ? -1 : idx;
    __syncthreads();

    *result = -1;
    for (int i = threadIdx.x; i < 256 && sharedResult[i] != -1; i += blockDim.x) {
        if (sharedResult[i] != -1 && (*result == -1 || sharedResult[i] < *result)) {
            *result = sharedResult[i];
        }
    }
}
