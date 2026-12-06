// task: Double 1D Moving Average filter
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float moving_average(float* values, int idx, int window_size) {
    int start = max(0, idx - window_size + 1);
    int count = min(window_size, idx - start + 1);
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += values[start + i]; // OOB read here: start + i could be out of bounds
    }
    return sum / count;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, int window_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = moving_average(input, idx, window_size);
    }
}
