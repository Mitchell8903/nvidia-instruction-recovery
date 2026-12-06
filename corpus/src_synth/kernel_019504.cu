// task: Normalize SIFT descriptor vector (float, L2 norm).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input descriptor vector of size 128 floats; output: pointer to output normalized descriptor vector of size 128 floats
// bounds: input and output vectors are of fixed size 128 floats
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 128) {
        // Calculate L2 norm
        float sum_of_squares = 0.0f;
        for (int i = 0; i < 128; ++i) {
            sum_of_squares += input[idx * 128 + i] * input[idx * 128 + i];
        }
        
        // Normalize
        float norm = __fsqrt_rn(sum_of_squares);
        if (norm != 0.0f) {
            output[idx * 128 + idx] = input[idx * 128 + idx] / norm; // Removed __syncthreads() here
        } else {
            output[idx * 128 + idx] = 0.0f; // Handle division by zero
        }
    }
}
