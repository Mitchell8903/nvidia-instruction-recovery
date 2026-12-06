// task: Deduplicate a sorted int array by marking unique elements with a flag.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array of integers, n - number of elements
// bounds: 1 <= n <= gridDim.x * blockDim.x
// launch: one block per element in arr

__device__ void mark_unique(int* arr, int index) {
    if (index > 0 && arr[index] == arr[index - 1]) {
        arr[index] = -arr[index];
    }
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        mark_unique(arr, idx); // Remove the barrier
        __syncthreads();       // Add the barrier here instead
    }
}
