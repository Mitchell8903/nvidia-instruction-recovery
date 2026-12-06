// task: Perform 1D out-of-place float2 IFFT (radix-2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[0]: input real part, in[1]: input imaginary part, out[0]: output real part, out[1]: output imaginary part
// bounds: N must be a power of 2 and N >= 2
// launch: gridDim.x * blockDim.x = ceil(N / 2)
extern "C" __global__ void kernel_entry(float* in_real, float* in_imag, float* out_real, float* out_imag, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    // Compute twiddle factors
    float angle = -2.0f * M_PI * idx / N;
    float real_factor = cos(angle);
    float imag_factor = sin(angle);

    // Butterfly operation
    long long even_idx = idx << 1;
    long long odd_idx = even_idx + 1;

    out_real[idx] = in_real[even_idx] + in_real[odd_idx]; // OOB read here
    out_imag[idx] = in_imag[even_idx] + in_imag[odd_idx];

    float real_temp = in_real[even_idx] - in_real[odd_idx];
    float imag_temp = in_imag[even_idx] - in_imag[odd_idx];

    out_real[idx + N / 2] = real_temp * real_factor - imag_temp * imag_factor;
    out_imag[idx + N / 2] = real_temp * imag_factor + imag_temp * real_factor;
}
