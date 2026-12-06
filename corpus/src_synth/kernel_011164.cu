// task: Normalize float column to [0, 1] range (min-max scaling).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array (float)
// bounds: grid size is number of elements in the array
// launch: one block per element

__device__ float min_value(float* data, int n) {
    __shared__ float s_min;
    if (threadIdx.x == 0) s_min = data[0];
    __syncthreads();
    for (int i = 1; i < blockDim.x; ++i) {
        s_min = fmin(s_min, data[i]);
    }
    __syncthreads();
    return s_min;
}

__device__ float max_value(float* data, int n) {
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = data[0];
    __syncthreads();
    for (int i = 1; i < blockDim.x; ++i) {
        s_max = fmax(s_max, data[i]);
    }
    __syncthreads();
    return s_max;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float local_min = min_value(input_data + idx * blockDim.x, blockDim.x);
    float local_max = max_value(input_data + idx * blockDim.x, blockDim.x);

    __syncthreads();

    float global_min = __shfl_sync(0xFFFFFFFF, local_min, 0);
    float global_max = __shfl_sync(0xFFFFFFFF, local_max, 0);

    if (global_max == global_min) {
        output_data[idx] = 0.0f; // Avoid division by zero
    } else {
        output_data[idx] = (input_data[idx] - global_min) / (global_max - global_min);
    }
}
