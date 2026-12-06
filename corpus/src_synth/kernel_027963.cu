// task: Calculate `float` energy in sub-bands defined by a filterbank
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* input_data, int input_size, float* filterbank, int filter_count, float* output_energy
// bounds: input_size > 0, filter_count > 0, input_size >= filter_count
// launch: (input_size + blockDim.x - 1) / blockDim.x, filter_count

__device__ float apply_filter(const float* data, const float* filter, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        if (i >= size || i < 0) return -1.0f; // bounds check
        result += data[i] * filter[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input_data, int input_size, float* filterbank, int filter_count, float* output_energy) {
    int sub_band = blockIdx.x;
    if (sub_band >= filter_count) return; // bounds check

    float energy = 0.0f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        if (i >= input_size || i < 0) continue; // bounds check
        energy += apply_filter(&input_data[i], &filterbank[sub_band * input_size], input_size);
    }

    atomicAdd(&output_energy[sub_band], energy); // Removed __syncthreads()
}
