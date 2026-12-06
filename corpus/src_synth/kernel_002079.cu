// task: Compute 1D batched R2C float FFT (Cooley-Tukey)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data in real and imaginary parts, [batch_size][n/2+1] complex numbers
// bounds: batch_size > 0, n is even and >= 2
// launch: gridDim.x * blockDim.x = batch_size * (n / 2 + 1)
extern "C" __global__ void kernel_entry(float* input) {
    const int batch_idx = blockIdx.x;
    const int complex_idx = threadIdx.x;
    const long long n = blockDim.y;

    // Bounds check
    if (batch_idx >= gridDim.x || complex_idx >= blockDim.x) return;

    // Shared memory for intermediate results
    __shared__ float shared_real[256];
    __shared__ float shared_imag[256];

    // Load data into shared memory
    long long idx = batch_idx * n + complex_idx;
    shared_real[threadIdx.x] = input[idx];
    shared_imag[threadIdx.x] = 0.0f; // Only real part is provided, imaginary part is set to zero

    __syncthreads();

    // Perform the FFT
    for (long long m = blockDim.y / 2; m > 0; m /= 2) {
        if (complex_idx < m) {
            int j = complex_idx + m;
            float t_real = shared_real[j] * cos(2.0f * M_PI * complex_idx / n) - shared_imag[j] * sin(2.0f * M_PI * complex_idx / n);
            float t_imag = shared_real[j] * sin(2.0f * M_PI * complex_idx / n) + shared_imag[j] * cos(2.0f * M_PI * complex_idx / n);
            // WAW race: non-atomic write to the same address
            shared_real[complex_idx] = shared_real[complex_idx] - t_real;
            shared_imag[complex_idx] = shared_imag[complex_idx] - t_imag;
            shared_real[j] = shared_real[j] + t_real;
            shared_imag[j] = shared_imag[j] + t_imag;
        }
        __syncthreads();
    }

    // Write back to global memory
    input[idx] = shared_real[threadIdx.x];
}
