// task: Dynamic EQ (float, biquad filter gain modulated by sidechain RMS)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_din - input audio buffer, out_dout - output audio buffer,
//         sr - sample rate, buf_size - buffer size,
//         coeffs - filter coefficients, gain_mod - sidechain RMS for gain modulation
// bounds: in_din and out_dout are at least buf_size floats each.
// launch: grid-stride loop, block size of 128 threads, dynamically configured blocks

__device__ float clip(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const float* in_din, float* out_dout, int sr,
                                        int buf_size, const float* coeffs, const float* gain_mod) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= buf_size) return;

    // Biquad filter coefficients
    const float a0 = coeffs[0];
    const float a1 = coeffs[1];
    const float a2 = coeffs[2];
    const float b1 = coeffs[3];
    const float b2 = coeffs[4];

    // Gain modulation from sidechain RMS
    const float gain = clip(gain_mod[idx], 0.0f, 2.0f); // Clamp between 0 and 2

    // Filter state (stored in shared memory for better performance)
    __shared__ float x1[128];
    __shared__ float x2[128];
    __shared__ float y1[128];
    __shared__ float y2[128];

    if (threadIdx.x < 2) {
        x1[threadIdx.x] = 0.0f;
        x2[threadIdx.x] = 0.0f;
        y1[threadIdx.x] = 0.0f;
        y2[threadIdx.x] = 0.0f;
    }
    // __syncthreads(); // Removed

    float in_sample = in_din[idx];
    float out_sample;

    if (idx > 0) {
        // Biquad filter equation
        out_sample = a0 * in_sample + a1 * x1[threadIdx.x] + a2 * x2[threadIdx.x] -
                    b1 * y1[threadIdx.x] - b2 * y2[threadIdx.x];

        // Update state variables
        x2[threadIdx.x] = x1[threadIdx.x];
        x1[threadIdx.x] = in_sample;
        y2[threadIdx.x] = y1[threadIdx.x];
        y1[threadIdx.x] = out_sample;
    } else {
        out_sample = 0.0f; // Handle first sample separately
    }

    out_dout[idx] = out_sample * gain;
}
