// task: Calculate isotopic purity of reporter ions (float, multi-channel subtraction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   reporter_ions: float array of reporter ion intensities
// bounds: gridDim.x = number of channels, blockDim.x = number of ions per channel
// launch: (number of channels) x (number of ions per channel)

__device__ float calculate_isotopic_purity(float* reporter_ions, int channel_index, int ion_index) {
    const int num_channels = gridDim.x;
    const int num_ions_per_channel = blockDim.x;

    long long global_index = static_cast<long long>(channel_index) * num_ions_per_channel + ion_index;

    // Bounds check
    if (global_index >= static_cast<long long>(num_channels) * num_ions_per_channel) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (int i = 0; i < num_ions_per_channel; ++i) {
        long long index = global_index + i;
        if (index >= static_cast<long long>(num_channels) * num_ions_per_channel) {
            break;
        }
        sum += reporter_ions[index];
    }

    return sum / num_ions_per_channel;
}

extern "C" __global__ void kernel_entry(float* reporter_ions, float* isotopic_purities) {
    int channel_index = blockIdx.x;
    int ion_index = threadIdx.x;

    float purity = calculate_isotopic_purity(reporter_ions, channel_index, ion_index);
    isotopic_purities[channel_index * blockDim.x + ion_index] = purity; // Removed __syncthreads() here
}
