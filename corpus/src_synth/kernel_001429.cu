// task: Pack input data from float32 to int8 for inference.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - input float data, output_data - output char data, num_elements - number of elements to pack
// bounds: input_data and output_data are at least num_elements in size
// launch: gridDim.x * blockDim.x should be greater than or equal to num_elements

extern "C" __global__ void kernel_entry(const float* input_data, char* output_data, int num_elements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_elements)) return;

    // Pack float to int8
    float f_val = input_data[index];
    int8_t i_val = static_cast<int8_t>(f_val);
    output_data[index] = i_val;  // Injected WAW race here
}
