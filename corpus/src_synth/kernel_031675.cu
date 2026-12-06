// task: Grid health index calculation (composite score from multiple metrics, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to device array of float values
// bounds: gridDim.x * blockDim.x elements in input_data
// launch: any grid and block configuration is valid

__device__ float calculate_metric1(float data) {
    // Example metric 1: square the value
    return data * data;
}

__device__ float calculate_metric2(float data) {
    // Example metric 2: take the absolute value
    return fmaxf(-data, data);
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float metric1 = calculate_metric1(input_data[idx]);
        float metric2 = calculate_metric2(input_data[idx]);

        // Calculate the composite score
        float health_index = metric1 * 0.5f + metric2 * 0.5f;

        output_data[idx] = health_index;
    }
}
