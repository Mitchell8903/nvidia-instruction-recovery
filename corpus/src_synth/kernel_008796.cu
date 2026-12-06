// task: Fast Fourier Transform (FFT) 1D column-wise (float, in-place, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int N) {
    extern __shared__ float shared_data[];

    // Load data into shared memory
    int idx = threadIdx.x;
    shared_data[idx] = data[idx];
    // Removed __syncthreads()

    // Perform in-place FFT using Cooley-Tukey algorithm with bit-reversal permutation
    int p = 1;
    while (p < N) {
        float w = -2 * M_PI / N * p;
        for (int k = 0; k < p; ++k) {
            float s_real = cosf(w * k);
            float s_imag = sinf(w * k);

            int a_idx = idx + k * 2 * p;
            int b_idx = idx + (k + p) * 2 * p;

            float a_real = shared_data[a_idx];
            float a_imag = shared_data[a_idx + N];

            float b_real = shared_data[b_idx];
            float b_imag = shared_data[b_idx + N];

            shared_data[a_idx] = a_real + s_real * b_real - s_imag * b_imag;
            shared_data[a_idx + N] = a_imag + s_real * b_imag + s_imag * b_real;

            shared_data[b_idx] = a_real - s_real * b_real + s_imag * b_imag;
            shared_data[b_idx + N] = a_imag - s_real * b_imag - s_imag * b_real;
        }
        p *= 2;
        // Added __syncthreads()
    }

    // Write result back to global memory
    data[idx] = shared_data[idx];
    data[idx + N] = shared_data[idx + N];
}
