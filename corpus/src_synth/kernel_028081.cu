// task: Linear interpolation resampling (float, upsampling by integer factor)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data (input float array), output_data (output float array), factor (upsampling factor)
// bounds: input_data length is a multiple of factor, output_data has enough space to hold the result
// launch: gridDim.x = ceil(input_length / (blockDim.x * factor)), blockDim.x = any positive integer
extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int factor) {
    const long long global_id = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long input_length = gridDim.x * blockDim.x / factor;

    if (global_id < input_length) {
        const long long input_index = global_id * factor;
        for (int i = 0; i < factor; ++i) {
            const float t = static_cast<float>(i) / factor;
            const long long output_index = global_id + i;
            if (output_index < gridDim.x * blockDim.x) {
                // Removed __syncthreads() here to introduce a raw data race
                output_data[output_index] = input_data[input_index] * (1.0f - t) + input_data[input_index + 1] * t;
            }
        }
    }
}
