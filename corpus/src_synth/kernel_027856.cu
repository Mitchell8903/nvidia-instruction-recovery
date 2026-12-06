// task: N-tap FIR filter for `float` mono audio (global memory for coefficients)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *input, int input_len, float *coeffs, int coeffs_len, float *output
// bounds: input_len > 0, coeffs_len > 0, input_len >= coeffs_len - 1
// launch: (input_len + 255) / 256, 1, 1

__device__ float applyFIRFilter(float sample, const float *coeffs, int coeffs_len) {
    float result = 0.0f;
    for (int i = 0; i < coeffs_len; ++i) {
        result += sample * coeffs[i];
        sample *= -1.0f; // Tap shift
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *input, int input_len, float *coeffs, int coeffs_len, float *output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= input_len - coeffs_len + 1) return; // Bounds check
    
    output[idx] = applyFIRFilter(input[idx], coeffs, coeffs_len); // WAW race here
}
