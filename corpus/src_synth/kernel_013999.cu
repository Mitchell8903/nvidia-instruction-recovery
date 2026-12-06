// task: Complex float 1D Delay-and-Sum Beamforming (frequency domain)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: complex input signal, out: complex output beamformed signal, delay: integer delay value, length: length of the input and output arrays
// bounds: 0 <= index < length for both in and out
// launch: grid stride loop with block size of (length/128)
extern "C" __global__ void kernel_entry(float2* in, float2* out, int delay, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Initialize output to zero
    out[idx].x = 0.0f;
    out[idx].y = 0.0f;

    // Delay-and-Sum Beamforming
    for (int i = -delay; i <= delay; ++i) {
        long long delayed_idx = idx + i;
        if (delayed_idx >= 0 && delayed_idx < length) {
            float2 delayed_sample = in[delayed_idx];
            out[idx].x += delayed_sample.x;
            out[idx].y += delayed_sample.y;
        }
    }

    // Removed __syncthreads()
}
