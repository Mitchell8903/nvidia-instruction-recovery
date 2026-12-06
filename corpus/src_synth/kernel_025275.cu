// task: General: Compute absolute difference of two int arrays
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void safe_access(int* arr, long long idx, int& value) {
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        value = arr[idx];
    } else {
        value = 0; // Default value if out of bounds
    }
}

extern "C" __global__ void kernel_entry(int* a, int* b, int* result, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int a_val, b_val;

    safe_access(a, idx, a_val);
    safe_access(b, idx, b_val);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    result[idx] = abs(a_val - b_val);
}
