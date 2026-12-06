// task: Digitally filter calorimeter signals using FIR filter (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_signal: input signal array of float, out_filtered: output filtered signal array of float, taps: FIR filter coefficients array of float, num_taps: number of FIR filter taps
// bounds: in_signal and out_filtered must be the same size; taps pointer is valid for num_taps elements; grid size * block size >= input size + num_taps - 1
// launch: 1D grid, 1D block

__device__ float interpolate(float x0, float x1, float alpha) {
    return (1.0f - alpha) * x0 + alpha * x1;
}

extern "C" __global__ void kernel_entry(float* in_signal, float* out_filtered, const float* taps, int num_taps) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int signal_size = gridDim.x * blockDim.x;

    if (global_idx < signal_size) {
        long long index = static_cast<long long>(global_idx);
        float sum = 0.0f;

        for (int i = 0; i < num_taps; ++i) {
            long long tap_index = index - i;
            if (tap_index >= 0 && tap_index < signal_size) {
                sum += in_signal[tap_index] * taps[i];
            }
        }

        out_filtered[global_idx] = sum;
    }
}
