// task: Transcribe simple monophonic melody (float, pitch detection and onset analysis)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* input: Input audio data, float* output: Output pitch and onset data
// bounds: input length is a multiple of blockDim.x, gridDim.x = 1
// launch: block size must be >= 32

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    // Initialize variables
    float prev_sample = 0.0f;
    float curr_sample = input[idx];
    float next_sample = input[(idx + 1)]; // Out-of-bounds read

    // Calculate pitch and onset
    float pitch = 0.0f;
    float onset = 0.0f;

    if (curr_sample > prev_sample && curr_sample > next_sample) {
        onset = 1.0f;
    }

    output[idx * 2] = pitch;
    output[idx * 2 + 1] = onset;
}
