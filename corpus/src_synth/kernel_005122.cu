// task: Search `int` array for first element that is not `0` or `1`
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int find_nonzero_or_one(int* arr, long long size) {
    __shared__ int shared_arr[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return -1; // Bounds check

    shared_arr[tid] = arr[idx]; // Write phase
    // Removed __syncthreads()

    if (tid == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            if (shared_arr[i] != 0 && shared_arr[i] != 1) {
                return idx + i;
            }
        }
    }

    return -1;
}

extern "C" __global__ void kernel_entry(int* arr, int* result, long long size) {
    *result = find_nonzero_or_one(arr, size);
}
