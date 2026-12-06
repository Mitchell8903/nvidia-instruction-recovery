// task: Calculate RMS amplitude cube over window, single precision
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculate_rms(float* data, int index, int window_size) {
    float sum = 0.0f;
    for (int i = -window_size / 2; i <= window_size / 2; ++i) {
        int idx = index + i;
        if (idx >= 0 && idx < window_size * window_size) {
            sum += data[idx] * data[idx];
        }
    }
    return sum / static_cast<float>(window_size);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int window_size, int num_elements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements - window_size + 1) {
        float rms_value = calculate_rms(input, index, window_size);
        output[index] = rms_value * rms_value * rms_value;
    }
}
