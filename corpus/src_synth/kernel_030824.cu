// task: Subtracting synthesis with time-varying filter coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_signal: input signal buffer (const float*), length: signal length (int), filter_coeffs: filter coefficients buffer (const float*), num_coeffs: number of filter coefficients (int), output_buffer: output signal buffer (float*)
// bounds: length > 0, num_coeffs > 0
// launch: grid-stride loop over input_signal elements

__device__ __forceinline__ void clamp(float& value) {
    if (value < 0.0f) value = 0.0f;
    else if (value > 1.0f) value = 1.0f;
}

extern "C" __global__ void kernel_entry(const float* input_signal, int length, const float* filter_coeffs, int num_coeffs, float* output_buffer) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float sum = 0.0f;
    for (int i = 0; i < num_coeffs; ++i) {
        int coeff_idx = idx - i + 1; // Shifted by +1
        if (coeff_idx >= 0 && coeff_idx < length) {
            sum += input_signal[coeff_idx] * filter_coeffs[i];
        }
    }

    output_buffer[idx] = sum;
}
