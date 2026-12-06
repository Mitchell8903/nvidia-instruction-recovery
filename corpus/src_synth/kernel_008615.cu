// task: Levels adjustment (float, input/output range mapping)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* input, size_t num_elements, float input_min, float input_max, float output_min, float output_max
// bounds: num_elements > 0, input_min <= input_max, output_min <= output_max
// launch: (num_elements + threads_per_block - 1) / threads_per_block blocks of threads_per_block threads each

__device__ float clamp(float value, float min_value, float max_value) {
    return fminf(fmaxf(value, min_value), max_value);
}

extern "C" __global__ void kernel_entry(float* input, size_t num_elements, float input_min, float input_max, float output_min, float output_max) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > num_elements) return;  // Change from >= to >

    float normalized_value = (input[index] - input_min) / (input_max - input_min);
    float clamped_normalized_value = clamp(normalized_value, 0.0f, 1.0f);
    float output_value = clamped_normalized_value * (output_max - output_min) + output_min;

    input[index] = output_value;
}
