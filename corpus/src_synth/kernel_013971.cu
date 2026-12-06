// task: Float 2D Power Spectral Density (2D FFT and magnitude squared)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: 2D complex array of floats, n: size of each dimension
// bounds: input must be allocated and accessible, n must be positive
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= n

__device__ float magnitudeSquared(float real, float imag) {
    return real * real + imag * imag;
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < n && idy < n) {
        float real = input[idx * 2 + idy * 2 * n];
        float imag = input[idx * 2 + 1 + idy * 2 * n];
        // Injected WAW data race vulnerability
        input[idx * 2 + idy * 2 * n] = magnitudeSquared(real, imag); // Non-atomic write
        input[idx * 2 + idy * 2 * n] = magnitudeSquared(real, imag); // Non-atomic write
    }
}
