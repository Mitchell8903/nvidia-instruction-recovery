// task: Vector sin approximation for float (C[i]=__sinf(A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array of floats; C - output array of floats
// bounds: A and C must be allocated with at least 'n' elements
// launch: grid-stride loop, n > 0

__device__ float sin_approx(float x) {
    const float a = 1.0f;
    const float b = 4.0f / (3.0f * M_PI);
    return a - ((a * x * x) / 2.0f) + (b * (x * x * x));
}

extern "C" __global__ void kernel_entry(float* A, float* C, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Out-of-bounds write vulnerability
        C[i] = sin_approx(A[i]);
    }
}
