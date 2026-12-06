// task: Batched windowing with window type selected by an int parameter
// injection_type: safe

#include <cuda_runtime.h>

// args:   window_type (int), input_data (float*), output_data (float*), window_size (int), num_windows (int)
// bounds: window_type is 0 for moving average, 1 for max pooling, others are undefined behavior
// launch: gridDim.x * blockDim.x >= num_windows

__device__ float moving_average(float sum, int count) {
    return count > 0 ? sum / count : 0.0f;
}

__device__ float max_pooling(float current_max, float new_value) {
    return new_value > current_max ? new_value : current_max;
}

extern "C" __global__ void kernel_entry(int window_type, float* input_data, float* output_data, int window_size, int num_windows) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= num_windows) {
        return;
    }

    float sum = 0.0f;
    float current_max = -__FLT_MAX__;
    for (int i = 0; i < window_size; ++i) {
        long long input_idx = global_idx * window_size + i;
        if (input_idx >= num_windows * window_size) {
            break;
        }
        sum += input_data[input_idx];
        current_max = max_pooling(current_max, input_data[input_idx]);
    }

    __syncthreads();

    if (window_type == 0) {
        output_data[global_idx] = moving_average(sum, window_size);
    } else if (window_type == 1) {
        output_data[global_idx] = current_max;
    }
}
