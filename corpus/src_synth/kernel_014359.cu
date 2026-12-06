// task: Quantize 2D float wavelet coefficients to int8
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int quantize(float value) {
    if (value < -128.0f) return -128;
    if (value > 127.0f) return 127;
    return static_cast<int>(value);
}

extern "C" __global__ void kernel_entry(float* input, int* output, long long width, long long height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float value = input[idx];
        // Remove the synchronization barrier
        output[idx] = quantize(value);
    }
}
