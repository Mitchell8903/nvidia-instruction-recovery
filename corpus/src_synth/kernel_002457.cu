// task: Perform C2R IFFT post-processing for double2 to double, exploiting symmetry
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    // Extract real and imaginary parts
    double real = input[idx].x;
    double imag = input[idx].y;

    // Apply symmetry
    double output_real = real - imag;
    double output_imag = real + imag;

    // Write to output array
    output[idx * 2] = output_real; // Remove __syncthreads()
    output[idx * 2 + 1] = output_imag;
}
