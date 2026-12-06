// task: Search `float` array for first element equal to `0.0f`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input float array, n - number of elements in A
// bounds: n > 0
// launch: grid stride loop; assumes enough blocks for all elements

__device__ int find_first_zero(float* A, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return -1;

    while (A[idx] != 0.0f && idx < n) {
        idx += blockDim.x * gridDim.x;
    }

    return idx < n ? idx : -1;
}

extern "C" __global__ void kernel_entry(float* A, int n, int* result) {
    // Remove the if (threadIdx.x == 0) guard to allow multiple threads to write
    // non-atomically to the same memory location.
    *result = find_first_zero(A + blockIdx.x * blockDim.x, blockDim.x);
}
