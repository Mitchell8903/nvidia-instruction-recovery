// task: Calculate the derivative of an ERI with respect to a Gaussian exponent, float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   eri: Input ERIs (float)
// bounds: eris is 1D array of size n*n*n*n
// launch: gridDim.x * blockDim.x == n, gridDim.y * blockDim.y == n, gridDim.z * blockDim.z == n

__device__ float calculate_derivative(float eri) {
    // Placeholder for derivative calculation logic
    return eri * 0.1f; // Example operation
}

extern "C" __global__ void kernel_entry(const float* eris, float* derivatives) {
    long long n = gridDim.x * blockDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (long long i = 0; i <= n; ++i) { // Change to i <= n to introduce out-of-bounds write
        long long offset = idx * n * n * n + i;
        derivatives[offset] = calculate_derivative(eris[offset]);
    }
}
