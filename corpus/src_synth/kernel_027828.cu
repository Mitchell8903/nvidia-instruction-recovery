// task: Clip float audio samples to range [-1.0, 1.0]
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   audio_samples - input/output array of float samples, size - number of elements in the array
// bounds: audio_samples points to a valid array with at least 'size' elements
// launch: gridDim.x * blockDim.x should be greater than or equal to 'size'
extern "C" __global__ void kernel_entry(float* audio_samples, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float sample = audio_samples[idx];
    if (sample > 1.0f) {
        audio_samples[idx] = 1.0f;
    } else if (sample < -1.0f) {
        audio_samples[idx] = -1.0f;
    }

    // Injected raw_data_race vulnerability: remove __syncthreads()
}
