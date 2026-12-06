// task: Batched mono to stereo upmixing for multiple sources (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mono_data - pointer to input mono audio data (float)
//         stereo_data - pointer to output stereo audio data (float)
//         num_samples - number of samples per source
// bounds: num_sources > 0, mono_data and stereo_data are properly aligned
// launch: blockDim.x = num_samples, gridDim.x = num_sources

extern "C" __global__ void kernel_entry(float* mono_data, float* stereo_data, int num_samples) {
    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= static_cast<long long>(num_samples)) {
        return;
    }

    // Read mono data
    float mono_sample = mono_data[sample_idx];

    // Upmix to stereo
    stereo_data[sample_idx * 2] = mono_sample;      // Left channel
    stereo_data[sample_idx * 2 + 1] = mono_sample;  // Right channel
}
