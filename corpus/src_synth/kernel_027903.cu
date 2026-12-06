// task: Digital reverberator - Schroeder-Moorer style comb filters (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_signal: input audio signal, out_buffer: output buffer, delay_line: delay line, taps: filter taps, gain: filter gain, mix: wet/dry mix
// bounds: in_signal and out_buffer must be at least (gridDim.x * blockDim.x) elements long. delay_line must be at least max(taps) elements long.
// launch: grid size of 1 block size of (num_samples / 32)
extern "C" __global__ void kernel_entry(float* in_signal, float* out_buffer, float* delay_line, int* taps, float gain, float mix) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float input_sample = in_signal[idx];
    float output_sample = 0.0f;

    for (int i = 0; i < taps[0]; ++i) {
        int delay_index = idx - taps[i] + delay_line[0];
        if (delay_index >= 0 && delay_index < gridDim.x * blockDim.x) {
            output_sample += gain * delay_line[i] * in_signal[delay_index];
        }
    }

    float wet_output = mix * output_sample;
    float dry_output = (1.0f - mix) * input_sample;

    out_buffer[idx] = wet_output + dry_output;
}
