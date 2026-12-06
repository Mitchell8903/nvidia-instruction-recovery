// task: Pre-emphasis and frame energy calculation for float audio frame
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_frame: input audio frame of floats
// bounds: audio_frame is at least frame_size elements long
// launch: grid stride loop, block size multiple of 32, grid size multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* audio_frame, float* output, int frame_size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < frame_size) {
        float pre_emphasis_coefficient = 0.97f;

        // Pre-emphasis
        if (index > 0) {
            audio_frame[index] -= pre_emphasis_coefficient * audio_frame[index - 1];
        }

        __syncthreads(); // Missing barrier here

        // Frame energy calculation
        float frame_energy = audio_frame[index] * audio_frame[index];

        output[index] = frame_energy;
    }
}
