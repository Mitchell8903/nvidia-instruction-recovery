// task: IIR filter biquad section calculation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in (input signal), out (output signal), b0, b1, b2, a1, a2 (filter coefficients)
// bounds: input and output arrays have the same length
// launch: gridDim.x * blockDim.x should be equal to array length

__device__ float iir_filter_section(float in, float* state, const float* coef) {
    // State vars
    static __shared__ float s[3];
    if (threadIdx.x < 3) {
        s[threadIdx.x] = state[threadIdx.x];
    }
    // __syncthreads();  // Removed synchronization barrier

    // Filter computation
    float out = coef[0] * in + coef[1] * s[0] + coef[2] * s[1] - coef[3] * s[2];

    // Update state
    s[2] = s[1];
    s[1] = s[0];
    s[0] = in;

    return out;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* biquad_coef, int length) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(length)) {
        float state[3] = {0.0f};
        for (int i = 0; i < length; ++i) {
            output[index + i] = iir_filter_section(input[index + i], state, biquad_coef);
        }
    }
}
