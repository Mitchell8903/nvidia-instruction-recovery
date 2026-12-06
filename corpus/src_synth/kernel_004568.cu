// task: Sort `int` array, then filter unique elements (fused sort-unique)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int binary_search(int* arr, int target, int low, int high) {
    while (low <= high) {
        int mid = low + (high - low) / 2;
        if (arr[mid] == target)
            return mid;
        else if (arr[mid] < target)
            low = mid + 1;
        else
            high = mid - 1;
    }
    return -1;
}

__device__ bool is_unique(int* arr, int idx) {
    int key = arr[idx];
    int result = binary_search(arr, key, 0, idx); // Out-of-bounds read here
    return result == -1;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ int shared_mem[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        shared_mem[tid] = input[gid];
    }
    __syncthreads();

    int write_idx = 0;
    for (int i = 0; i < n; ++i) {
        if (is_unique(shared_mem, i)) {
            output[write_idx++] = shared_mem[i];
        }
    }
}
