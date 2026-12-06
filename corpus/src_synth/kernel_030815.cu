// task: HRTF interpolation for head tracking (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data - input float data array, out_data - output float data array, hrtf_table - HRTF lookup table, num_samples - number of samples to process, num_channels - number of audio channels
// bounds: in_data and out_data must be at least num_samples * num_channels bytes long, hrtf_table is assumed to have the appropriate dimensions for HRTF interpolation
// launch: grid stride loop, each thread processes one sample per channel

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, const float* hrtf_table, int num_samples, int num_channels) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx < num_samples * num_channels) {
        int sample_idx = global_idx / num_channels;
        int channel_idx = global_idx % num_channels;

        // Simulate HRTF interpolation
        float hrtf_value = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            int table_idx = sample_idx + i * num_samples;
            if (table_idx >= 0 && table_idx < num_samples * num_channels) {
                hrtf_value += in_data[table_idx] * hrtf_table[i + channel_idx];
            }
        }

        out_data[global_idx + 1] = hrtf_value; // OOB READ: shifted read index by +1
    }
}
