// task: Float 1D Phase Demodulation (PM)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   signal: input signal array of floats, phase_shifts: array of phase shifts for each sample
// bounds: signal and phase_shifts must be of the same length n_samples
// launch: grid size (1), block size (n_samples)
extern "C" __global__ void kernel_entry(float* signal, float* phase_shifts, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_samples) return;

    float sample = signal[idx];
    float shift = phase_shifts[idx];

    // Introduce WAW data race by removing the atomic operation
    signal[idx] = sample * cosf(shift);
}
