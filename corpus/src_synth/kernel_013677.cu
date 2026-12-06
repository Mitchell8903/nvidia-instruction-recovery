// task: MRI parallel imaging (GRAPPA/SENSE) reconstruction, complex float, unaliasing
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input complex floats in shared memory, [input_size]
// bounds: input_size is a power of 2 and greater than or equal to 4
// launch: block size must be a power of 2 and less than or equal to the warp size

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int input_size) {
    __shared__ float shared_input[512];

    // Load data into shared memory
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < input_size) {
        shared_input[threadIdx.x] = input_data[global_idx];
    }

    // Perform unaliasing operation (example: averaging neighboring pixels)
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx < input_size) {
        float avg = (shared_input[threadIdx.x] + shared_input[(threadIdx.x + 1) % input_size]) / 2.0f;
        output_data[output_idx] = avg;
    }
}
