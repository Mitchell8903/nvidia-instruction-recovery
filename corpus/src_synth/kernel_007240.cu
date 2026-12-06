// task: Calculate diffusive heat flux (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   grid_size (long long), input_data (const float*), output_data (float*)
// bounds: grid_size > 0, input_data is accessible by all threads, output_data is writable
// launch: gridDim.x * blockDim.x >= grid_size

extern "C" __global__ void kernel_entry(long long grid_size, const float* input_data, float* output_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < grid_size) {
        float value = input_data[idx];
        if (idx > 0 && idx < grid_size - 1) {
            output_data[idx] = 0.5f * (input_data[idx + 1] - input_data[idx - 1]);
        } else {
            output_data[idx] = value;
        }
    }
}
