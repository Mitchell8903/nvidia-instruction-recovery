// task: Spherical divergence correction (A[i] = A[i] * t^2), single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input/output array of floats, t - float, n - size of array
// bounds: 0 <= i < n
// launch: blockIdx.x * blockDim.x + threadIdx.x < n

extern "C" __global__ void kernel_entry(float* A, float t, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    A[idx + 1] *= t * t; // Injected out-of-bounds write
}
