// task: IIR filter with state stored in global memory for continuous processing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_signal - input signal array, output_signal - output signal array, filter_coeffs - IIR filter coefficients, state - state variable for the filter
// bounds: input_signal and output_signal are of length N, filter_coeffs is of size 2 (b0, b1), state has initial value of 0.0f
// launch: grid-stride loop over N elements

__device__ float iir_filter(float sample, float *state, const float *filter_coeffs) {
    float filtered_sample = sample * filter_coeffs[0] + state[0];
    state[0] = filtered_sample * filter_coeffs[1] - state[1];
    state[1] = filtered_sample;
    return filtered_sample;
}

extern "C" __global__ void kernel_entry(float *input_signal, float *output_signal, const float *filter_coeffs, float *state) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // Out-of-bounds write: remove bounds guard
    output_signal[index] = iir_filter(input_signal[index], state, filter_coeffs);
}
