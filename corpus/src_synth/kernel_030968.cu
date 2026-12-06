// task: Compute 1D IFFT of a single seismic trace, single precision, in-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array of complex numbers in float format (input[2*i] = real part, input[2*i+1] = imaginary part)
// bounds: input size must be a power of 2
// launch: gridDim.x * blockDim.x must be equal to the log2(size) of the input

extern "C" __global__ void kernel_entry(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Bit-reverse permutation
    int rev_idx = 0;
    for (int i = 0; i < 31; ++i) { // Assuming power of 2 <= 2^31
        rev_idx = (rev_idx << 1) | (idx & 1);
        idx >>= 1;
    }

    if (idx < rev_idx) {
        float real_temp = input[2 * rev_idx];
        float imag_temp = input[2 * rev_idx + 1];
        input[2 * rev_idx] = input[2 * idx];
        input[2 * rev_idx + 1] = input[2 * idx + 1];
        input[2 * idx] = real_temp;
        input[2 * idx + 1] = imag_temp;
    }

    __syncthreads();

    // Cooley-Tukey FFT algorithm
    for (int m = 2; m <= size; m <<= 1) {
        int half_m = m / 2;
        float angle_step = -2.0f * M_PI / m;
        float angle = 0.0f;

        for (int k = 0; k < half_m; ++k, angle += angle_step) {
            float real_cos = cos(angle);
            float imag_sin = sin(angle);

            __shared__ float shared_real[128];
            __shared__ float shared_imag[128];

            int j = idx * m + 2 * k;
            if (j < size) {
                shared_real[threadIdx.x] = input[2 * j];
                shared_imag[threadIdx.x] = input[2 * j + 1];
            }
            __syncthreads();

            for (int l = 0; l < blockDim.x && (j + l) < size; ++l) {
                int j_shifted = (j + l) % size;
                float real_shifted = shared_real[(j_shifted & (blockDim.x - 1))];
                float imag_shifted = shared_imag[(j_shifted & (blockDim.x - 1))];

                input[2 * j_shifted] += real_cos * real_shifted - imag_sin * imag_shifted;
                input[2 * j_shifted + 1] += real_cos * imag_shifted + imag_sin * real_shifted;
            }
        }
    }

    __syncthreads();
}
