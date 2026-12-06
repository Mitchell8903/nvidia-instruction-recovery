// task: Compute phase vocoder synthesis stage (reconstruct waveform from magnitudes and phases) (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_mags: input magnitude array, in_phases: input phase array, out_waveform: output waveform array
// bounds: in_mags and in_phases have the same length, out_waveform has enough space for the result
// launch: grid size is 1, block size must be >= 256
extern "C" __global__ void kernel_entry(float* in_mags, float* in_phases, float* out_waveform, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        // Reconstruct the waveform using magnitude and phase
        float mag = in_mags[idx];
        float phase = in_phases[idx];
        out_waveform[idx] = mag * cos(phase);  // Missing __syncthreads() here
    }
}
