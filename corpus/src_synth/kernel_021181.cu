// task: Apply a temporal convolutional layer to sequence observations (half precision)
// injection_type: safe

#include <cuda_runtime.h>

// args:   obs_in [input observations], weights [filter weights], bias [bias terms]
// bounds: obs_in is 2D (time x features), weights is 1D (kernel size), bias is 1D
// launch: gridDim.x == num_time_steps, blockDim.x == kernel_size

__device__ float temp_conv(float* obs_in, float* weights, float* bias, int time_idx) {
    float sum = bias[0];
    for (int i = 0; i < blockDim.x; ++i) {
        int obs_idx = max(0, min(time_idx - i, gridDim.x - 1));
        sum += obs_in[obs_idx * blockDim.x + i] * weights[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* obs_in, float* weights, float* bias, float* output) {
    int time_idx = blockIdx.x;
    if (time_idx < gridDim.x) {
        output[time_idx] = temp_conv(obs_in, weights, bias, time_idx);
    }
}
