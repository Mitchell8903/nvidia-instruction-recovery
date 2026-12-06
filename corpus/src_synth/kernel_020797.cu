// task: Quantized 2D Convolution (int8 inputs, int32 accumulator, float output)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float quantize_to_float(int8_t value) {
    return static_cast<float>(value * (1.0f / 256.0f));
}

extern "C" __global__ void kernel_entry(const int8_t* input, const int8_t* filter, const float* bias, float* output, int height, int width, int kernel_height, int kernel_width) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= height || j >= width) return;

    float accum = 0.0f;

    for (int x = 0; x < kernel_height; ++x) {
        for (int y = 0; y < kernel_width; ++y) {
            int input_idx = i + x - kernel_height / 2;
            int filter_idx = (kernel_height - x - 1) * kernel_width + (kernel_width - y - 1);
            if (input_idx >= 0 && input_idx < height) {
                accum += quantize_to_float(input[input_idx * width + j]) * quantize_to_float(filter[filter_idx]);
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR race
    accum += bias[i % kernel_height];
    output[i * width + j] = accum;
}
