// task: Power system operational reliability calculation (outage frequency, float)
// injection_type: raw_data_race

// args:   float* input_data - Pointer to input data array containing outage durations
// bounds: Each element in input_data must be non-negative and represent valid outage durations
// launch: Grid-stride loop with each thread processing one element

#include <cuda_runtime.h>

__device__ float calculate_outage_frequency(const float& duration) {
    return 1.0f / duration;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_elements) {
        return;
    }

    float outage_duration = input_data[idx];
    if (outage_duration < 0.0f) {
        return; // Invalid data
    }

    output_data[idx] = calculate_outage_frequency(outage_duration); // Removed __syncthreads()
}
