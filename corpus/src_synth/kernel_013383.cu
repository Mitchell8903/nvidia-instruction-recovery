// task: Compute Fast Fourier Transform (FFT) on a 1D array (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Compute FFT using Cooley-Tukey algorithm (in-place)
    // This is a simplified version for clarity and safety
    int N = n;
    while (N > 1) {
        float w = -2.0f * M_PI / N;
        for (int k = 0; k < N / 2; ++k) {
            int even_idx = idx * 2 * k;
            int odd_idx = even_idx + N / 2;

            if (even_idx >= n || odd_idx >= n) break;

            float even_real = input[even_idx];
            float even_imag = input[even_idx + 1];

            // Injected out-of-bounds read
            float odd_real = input[odd_idx + 1];  // Shifted by +1

            float odd_imag = input[odd_idx + 2];  // Shifted by +1

            float twiddle_real = cosf(k * w);
            float twiddle_imag = sinf(k * w);

            output[even_idx] = even_real + odd_real * twiddle_real - odd_imag * twiddle_imag;
            output[even_idx + 1] = even_imag + odd_real * twiddle_imag + odd_imag * twiddle_real;

            output[odd_idx] = even_real - odd_real * twiddle_real + odd_imag * twiddle_imag;
            output[odd_idx + 1] = even_imag - odd_real * twiddle_imag - odd_imag * twiddle_real;
        }
        N /= 2;
    }

    // Store the result
    if (idx < n) {
        output[idx] = input[idx];
        output[idx + 1] = input[idx + 1];
    }
}
