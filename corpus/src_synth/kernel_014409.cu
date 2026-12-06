// task: 1D inverse Haar DWT for even-indexed coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input data array of size n (must be power of 2)
// bounds: n must be a power of 2, 0 <= i < n
// launch: gridDim.x * blockDim.x >= n / 2, blockDim.x is even

__device__ float inverse_haar_step(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n / 2) return;

    // Calculate the index of the corresponding even-indexed element
    int even_idx = idx * 2;

    // Introduce out-of-bounds read vulnerability
    x[even_idx] = inverse_haar_step(x[even_idx], x[even_idx + 1]); // Change to x[even_idx + 1]
}
