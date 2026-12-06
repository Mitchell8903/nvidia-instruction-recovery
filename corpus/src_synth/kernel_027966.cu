// task: Simple delay effect (float, fixed delay, circular buffer in global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void apply_delay(float value, float *buffer, int index, int buffer_size) {
    buffer[index] = value; // Missing __syncthreads() here
}

extern "C" __global__ void kernel_entry(float *input, float *output, int delay, float *buffer, int buffer_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < buffer_size) {
        apply_delay(input[idx], buffer, idx, buffer_size);
        output[idx] = (idx >= delay) ? buffer[idx - delay] : 0.0f;
    }
}
