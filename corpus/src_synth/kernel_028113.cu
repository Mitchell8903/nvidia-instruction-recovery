// task: Generate silence for a specified duration (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   silence_duration : float - Duration in seconds to generate silence
// bounds: silence_duration must be non-negative
// launch: grid stride loop with implicit bounds check

extern "C" __global__ void kernel_entry(float* output, int samples_per_second, float silence_duration) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long local_idx = 0;

    while (local_idx < silence_duration * samples_per_second) {
        if (global_idx < silence_duration * samples_per_second) {
            output[global_idx] = 0.0f; // Silence
        }
        global_idx += gridDim.x * blockDim.x;
        ++local_idx;
    }
}
