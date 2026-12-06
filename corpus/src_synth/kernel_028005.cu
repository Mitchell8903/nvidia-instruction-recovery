// task: Flanger with `double` precision LFO for fine control
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   samples: pointer to input samples (double), length: number of samples, lfo_freq: LFO frequency (double)
// bounds: samples is aligned to 16 bytes, length is a positive integer, lfo_freq is a non-negative double
// launch: grid stride loop over samples

__device__ double interpolate(double a, double b, double t) {
    return a * (1.0 - t) + b * t;
}

extern "C" __global__ void kernel_entry(double* samples, int length, double lfo_freq) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(length)) return;

    // Calculate LFO phase
    const double lfo_phase = fmod(idx * lfo_freq / 44100.0, 1.0);
    const double lfo_value = sin(lfo_phase * 2 * M_PI);

    // Interpolate between two samples based on LFO value
    const long long base_idx = idx - static_cast<long long>(lfo_value * length / 2 + 0.5);
    const long long next_idx = base_idx + 1;

    if (base_idx < 0 || next_idx >= length) return;

    const double t = fmod(lfo_value * length / 2 + 0.5, 1.0);
    samples[idx] = interpolate(samples[base_idx], samples[next_idx], t); // Removed __syncthreads()
}
