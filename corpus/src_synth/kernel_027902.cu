// task: Apply a 4th order Chebyshev Type I high-pass filter (double, direct form II)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: double* - Input signal data
//         output_data: double* - Output signal data
//         filter_coeffs: double[10] - Coefficients of the Chebyshev Type I high-pass filter (a0, a1, ..., a4)
//         num_samples: int - Number of samples in the input and output signals
// bounds: num_samples > 0
// launch: grid stride loop
extern "C" __global__ void kernel_entry(double* input_data, double* output_data, const double filter_coeffs[10], int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    const double a0 = filter_coeffs[0];
    const double a1 = filter_coeffs[1];
    const double a2 = filter_coeffs[2];
    const double a3 = filter_coeffs[3];
    const double a4 = filter_coeffs[4];

    __shared__ double s_buffer[5];

    if (idx < 5) {
        s_buffer[idx] = idx == 0 ? input_data[0] : 0.0;
    } else {
        s_buffer[idx % 5] = input_data[idx];
    }
    // Removed the missing __syncthreads() here
    output_data[idx] = a0 * s_buffer[idx % 5] - a1 * s_buffer[(idx + 1) % 5] - a2 * s_buffer[(idx + 2) % 5] - a3 * s_buffer[(idx + 3) % 5] - a4 * s_buffer[(idx + 4) % 5];
}
