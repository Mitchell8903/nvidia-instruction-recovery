// task: Int16 1D FIR filter with saturation arithmetic
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    short* input,
    short* output,
    const short* taps,
    int length,
    int num_taps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    int half_taps = num_taps / 2;
    long long acc = 0;

    for (int i = -half_taps; i <= half_taps; ++i) {
        int tap_idx = idx + i;
        if (tap_idx < 0 || tap_idx >= length) continue;

        int coeff_idx = (half_taps + i) % num_taps;
        short coeff = taps[coeff_idx];

        acc += static_cast<long long>(input[tap_idx]) * coeff;
    }

    // Saturate the result
    if (acc > SHRT_MAX) {
        output[idx] = SHRT_MAX;
    } else if (acc < SHRT_MIN) {
        output[idx] = SHRT_MIN;
    } else {
        output[idx] = static_cast<short>(acc);
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
