// task: Float 1D Deconvolution (using FFT division)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int input_size, int filter_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size || idx >= filter_size) return;

    // Injected WAW data race vulnerability
    output[idx] = 0.0f; // Non-atomic write instead of atomicAdd

    float sum = 0.0f;
    for (int j = 0; j < filter_size; ++j) {
        if (idx - j >= 0 && idx - j < input_size) {
            sum += input[idx - j] * filter[j];
        }
    }

    // Unnecessary atomic operation removed
}
