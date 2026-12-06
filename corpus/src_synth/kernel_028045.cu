// task: Batched wavetable synthesis for multiple voices (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* output: Output buffer to store synthesized audio
// bounds: int num_voices: Number of voices, [1, MAX_VOICES]
//         int samples_per_voice: Number of samples per voice, [1, 4096]
//         const float* wavetables: Array of wavetables for each voice, [num_voices * WAVELENGTH]
//         const float* frequencies: Frequencies for each voice in Hz, [num_voices]
//         const int* phases: Phases for each voice in samples, [num_voices]
// launch: num_threads_per_block = 128, grid_size = (num_voices + 127) / 128

extern "C" __global__ void kernel_entry(float* output, int num_voices, int samples_per_voice, const float* wavetables, const float* frequencies, const int* phases) {
    const int voice_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (voice_idx >= num_voices) return;

    const int wavelength = 2048; // Assuming all voices use the same fixed wavelength
    const int output_index = voice_idx * samples_per_voice;
    float phase_incr = frequencies[voice_idx] / 44100.0f * wavelength;

    __shared__ float shared_phases[128];
    shared_phases[threadIdx.x] = phases[voice_idx];
    __syncthreads();

    for (int sample_idx = 0; sample_idx < samples_per_voice; ++sample_idx) {
        int phase = (int)(shared_phases[threadIdx.x] + phase_incr * sample_idx);
        if (phase >= wavelength) phase -= wavelength;
        if (phase < 0) phase += wavelength;

        output[output_index + sample_idx] = wavetables[voice_idx * wavelength + phase];
    }
}
