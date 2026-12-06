// task: Update mean-field parameters for a categorical latent variable (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: [in] array of observed data points, type float
// bounds: input_data_size is the number of data points
// launch: gridDim.x * blockDim.x >= input_data_size

__device__ __forceinline__ float compute_mean(const float* input_data, int idx) {
    return input_data[idx];
}

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int input_data_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(input_data_size)) { // Modified to introduce OOB write
        float mean_value = compute_mean(input_data, idx);
        output[idx] = mean_value; // Out-of-bounds write here
    }
}
