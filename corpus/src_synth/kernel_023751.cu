// task: 2D FDM with int8 coefficients for a lookup table (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   lut_data: pointer to int8 lookup table data, float input_value
// bounds: 0 <= lut_index < 256
// launch: gridDim.x * blockDim.x >= 1

__device__ int8_t lookup(const int8_t* lut_data, int lut_index) {
    return lut_data[lut_index];
}

extern "C" __global__ void kernel_entry(const int8_t* lut_data, float* output, const float input_value) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= 256) {
        return;
    }

    // Perform lookup and cast to float
    float result = static_cast<float>(lookup(lut_data, static_cast<int>(input_value) + 1)); // Shift read index by +1

    // Store the result
    output[thread_id] = result;
}
