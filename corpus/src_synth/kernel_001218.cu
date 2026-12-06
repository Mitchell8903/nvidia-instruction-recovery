// task: Element-wise `cbrt` (C[i]=cbrt(A[i])), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of floats, C - output array of floats
// bounds: A and C have same length n, n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float cbrt_device(float x) {
    return cbrtf(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Remove bounds guard
        C[idx] = cbrt_device(A[idx + 1]);  // Shift read index by +1
    }
}
