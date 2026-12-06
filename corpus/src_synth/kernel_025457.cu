// task: Pack float data to quantized int8 (float to int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input float array
// bounds: input_data is valid for 0 <= i < num_elements
// launch: at least one block with enough threads for all elements
extern "C" __global__ void kernel_entry(float* input_data, char* output_data, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float value = input_data[idx];
    // Removed the synchronization barrier
    int8_t quantized_value = static_cast<int8_t>(value);
    output_data[idx] = quantized_value;
}
