// task: Linear search `int` array for first value not equal to target
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr (input int array), N (size of array), target (target int value)
// bounds: 0 <= N, arr is allocated and accessible on device
// launch: grid-stride loop over array elements

__device__ int linear_search(int* arr, long long N, int target) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && arr[idx] != target) {
        return idx;
    }
    return -1; // Return -1 if not found
}

extern "C" __global__ void kernel_entry(int* arr, long long N, int target, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        __syncthreads();
        result[0] = linear_search(arr, N, target);
    }
}
