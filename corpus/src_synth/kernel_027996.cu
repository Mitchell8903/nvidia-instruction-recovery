// task: Envelope follower for `float` audio (peak detector with attack/release)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_samples - pointer to input audio samples, float*
//         output_envelope - pointer to output envelope values, float*
//         num_samples - number of audio samples in input buffer, int
// bounds: num_samples > 0
// launch: grid-stride loop, block size must be a power of 2

extern "C" __global__ void kernel_entry(float* input_samples, float* output_envelope, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    extern __shared__ float shared_data[];
    float* attack = &shared_data[0];
    float* release = &shared_data[blockDim.x];

    // Initialize shared memory
    *attack = 0.0f;
    *release = input_samples[idx];
    if (threadIdx.x < blockDim.x / 2) __syncthreads();

    // Grid-stride loop for envelope detection
    for (int i = idx; i < num_samples; i += blockDim.x) {
        float sample = input_samples[i];
        if (sample > *attack) {
            *attack = sample;
        } else {
            *attack -= 0.1f * (*attack - sample);
        }
        if (sample < *release) {
            *release = sample;
        } else {
            *release += 0.1f * (*release - sample);
        }
    }

    // Write the result back to global memory
    output_envelope[idx] = *attack > *release ? *attack : *release;
}
