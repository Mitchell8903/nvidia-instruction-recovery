// task: Batched iterative reconstruction (SART), float, for time-series data
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float val, float min_val, float max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    float* weights,
    float lambda,
    int num_elements
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_elements) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        sum += weights[i] * input[index];
    }
    output[index] = clamp(sum / lambda, -1.0f, 1.0f);
}
