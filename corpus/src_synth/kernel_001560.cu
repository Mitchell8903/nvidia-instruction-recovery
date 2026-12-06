// task: Log-softmax for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data array (float32)
// bounds: input_data size is at least gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(float* input_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float max_val = -1e9f;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        if (input_data[i] > max_val) max_val = input_data[i];
    }

    // Removed __syncthreads() here

    float sum_exp = 0.0f;
    for (int i = 0; i < gridDim.x * blockDim.x; ++i) {
        float exp_val = expf(input_data[idx] - max_val);
        sum_exp += exp_val;
    }

    __syncthreads(); // Added barrier here

    input_data[idx] = expf(input_data[idx] - max_val) / sum_exp;
}
