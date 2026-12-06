// task: Interpolated FIR filter for fractional delay (float, texture for coefficients, fractional taps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input signal, out - output signal, coef - coefficient texture, delay - fractional delay, len - length of input signal
// bounds: 0 <= delay < len, all pointers are valid and aligned for access
// launch: grid-stride loop with stride = blockDim.x * gridDim.x

__device__ float interpolate(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

extern "C" __global__ void kernel_entry(const float* in, float* out, const float4* coef, float delay, int len) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < len; i += stride) {
        int index = __float2int_rd(i - delay);
        if (index >= 0 && index < len - 1) {
            float frac = delay - index;
            out[i] = 0.0f; // Removed __syncthreads()
            float4 c = coef[index];
            out[i] = c.x * interpolate(frac) + c.y * interpolate(1.0f - frac);
        } else {
            out[i] = 0.0f;
        }
    }
}
