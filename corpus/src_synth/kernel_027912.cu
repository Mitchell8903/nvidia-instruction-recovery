// task: FIR filter for `int8` audio with `int16` accumulator
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input signal (int8), out: output signal (int16), taps: filter coefficients (float), num_taps: number of taps, len: length of input signal
// bounds: len > 0, num_taps > 0, taps[num_taps] is initialized
// launch: grid-stride loop over the input signal

extern "C" __global__ void kernel_entry(const int8_t* in, int16_t* out, const float* taps, int num_taps, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    int16_t acc = 0;
    for (int i = -num_taps / 2; i <= num_taps / 2; ++i) {
        long long in_idx = idx + i;
        if (in_idx < 0 || in_idx >= len) continue;
        // WAW race introduced here
        acc += static_cast<int16_t>(static_cast<int16_t>(in[in_idx]) * taps[i + num_taps / 2]);
    }
    out[idx] = acc;
}
