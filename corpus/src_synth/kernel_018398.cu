// task: L2 pooling, 2x2 kernel, stride 2, float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width_in, 
    int height_in, 
    int channels) {
    
    int x = blockIdx.x * 2 + threadIdx.x;
    int y = blockIdx.y * 2 + threadIdx.y;

    if (x >= width_in || y >= height_in) return;

    float sum = 0.0f;
    for (int c = 0; c < channels; ++c) {
        sum += input[(y * width_in + x) * channels + c];
        sum += input[((y + 1) * width_in + x) * channels + c];
        sum += input[(y * width_in + (x + 1)) * channels + c];
        sum += input[((y + 1) * width_in + (x + 1)) * channels + c];
    }

    // Remove __syncthreads()
    output[y * (width_in / 2) * channels + x * channels] = sum / 4.0f;
}
