// task: Apply a 3rd order Butterworth low-pass filter (float, direct form I)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_signal: pointer to input signal, output_signal: pointer to output signal, filter_coeffs: pointer to filter coefficients, n: number of samples
// bounds: input_signal and output_signal must be non-null pointers; filter_coeffs must point to an array of 6 floats (a0, a1, a2, b0, b1, b2); n > 0
// launch: kernel must be launched with at least one block containing one thread

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, const float* filter_coeffs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    static __shared__ float s_buffer[3];
    extern __shared__ char temp[];

    // Initialize shared memory
    for (int i = 0; i < 3; ++i) {
        s_buffer[i] = (idx - i < 0) ? input_signal[0] : (idx - i >= n) ? input_signal[n-1] : input_signal[idx - i];
    }
    __syncthreads();

    float a0 = filter_coeffs[0];
    float a1 = filter_coeffs[1];
    float a2 = filter_coeffs[2];
    float b0 = filter_coeffs[3];
    float b1 = filter_coeffs[4];
    float b2 = filter_coeffs[5];

    // Apply Butterworth low-pass filter
    output_signal[idx + 1] = s_buffer[2] * a0 + s_buffer[1] * a1 + s_buffer[0] * a2 -
                         output_signal[idx - 1] * b1 - output_signal[idx - 2] * b2;
}
