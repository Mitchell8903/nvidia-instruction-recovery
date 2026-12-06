// task: Vector add in-place (A[i]+=B[i])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A (output), B (input), n (number of elements)
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A, const float* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Change to out-of-bounds read
        A[idx] += B[idx];
    }
}
