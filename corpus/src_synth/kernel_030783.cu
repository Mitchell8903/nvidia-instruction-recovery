// task: Wigner-Ville distribution calculation for time-frequency analysis (complex float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: input complex float signal, len_input: length of the input signal
// bounds: len_input is positive
// launch: grid-stride loop over input indices

__device__ float wigner_ville(float real, float imag) {
    // Placeholder for Wigner-Ville distribution calculation
    return real * real + imag * imag;
}

extern "C" __global__ void kernel_entry(float* input_signal, int len_input, float* output_distribution) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= len_input) { // Out-of-bounds read introduced here
        // Example Wigner-Ville distribution calculation
        float real = input_signal[idx];
        float imag = 0.0f; // Assuming zero imaginary part for simplicity
        float wv = wigner_ville(real, imag);

        output_distribution[idx] = wv;
    }
}
