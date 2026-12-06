// task: Calculate Shannon entropy of base frequencies in regions, `float` output.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data (char)
// bounds: gridDim.x * blockDim.x == number_of_regions
// launch: 1 block per region

__device__ float calculate_entropy(float* freqs) {
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        if (freqs[i] > 0.0f) {
            sum += freqs[i] * log2(freqs[i]);
        }
    }
    return -sum;
}

extern "C" __global__ void kernel_entry(char* input_data, float* output_data, int num_regions) {
    const int region_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (region_idx >= num_regions) {
        return;
    }

    // Assuming each region has 4 base frequencies stored as floats
    float freqs[4];
    for (int i = 0; i < 4; ++i) {
        freqs[i] = static_cast<float>(input_data[region_idx * 4 + i]);
    }

    output_data[blockIdx.x * blockDim.x] = calculate_entropy(freqs);
}
