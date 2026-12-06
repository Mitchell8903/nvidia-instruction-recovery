// task: FIR filter with `__ushfl_sync` for reducing partial sums (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - input float array, size - number of elements in input_data, taps - filter coefficients array, num_taps - number of filter coefficients
// bounds: size > 0, num_taps > 0, size >= num_taps
// launch: (size + blockDim.x - 1) / blockDim.x blocks

extern "C" __global__ void kernel_entry(float* input_data, float* taps, float* output_data, int size, int num_taps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float partial_sum = 0.0f;
    for (int i = 0; i < num_taps; ++i) {
        int tap_idx = idx - i;
        if (tap_idx < 0 || tap_idx >= size) continue;
        partial_sum += input_data[tap_idx] * taps[i];
    }
    // WAW race introduced here: atomicAdd removed
    output_data[idx] = partial_sum; // Non-atomic write to shared memory
}
