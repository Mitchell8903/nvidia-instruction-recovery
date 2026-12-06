// task: General: Batch process float distance calculations with thread-block specific data
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input array of floats), B (output array of floats), n (number of elements)
// bounds: A and B are allocated with size at least n, n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* A, float* B, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Modified line to introduce OOB write
        B[idx] = A[idx];
    }
}
