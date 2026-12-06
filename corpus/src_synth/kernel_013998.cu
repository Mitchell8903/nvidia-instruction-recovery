// task: Float 1D Delay-and-Sum Beamforming (time domain)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input signal, len: signal length, delays: delay array, num_delays: number of delays, out: output beamformed signal
// bounds: 0 <= i < len for input signal, 0 <= d < num_delays
// launch: grid size = ceil(len / blockDim.x), block size = blockDim.x

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(const float* in, int len, const int* delays, int num_delays, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    out[idx] = 0.0f;
    for (int d = 0; d < num_delays; ++d) {
        int delay_idx = idx - delays[d];
        if (delay_idx >= 0 && delay_idx < len) {
            out[idx + 1] += in[delay_idx]; // Out-of-bounds write
        }
    }
}
