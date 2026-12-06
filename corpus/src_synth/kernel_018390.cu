// task: Global average pooling over spatial dimensions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float average(float* input, int height, int width) {
    float sum = 0.0f;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            sum += input[y * width + x];
        }
    }
    return sum / (height * width);
}

extern "C" __global__ void kernel_entry(float* output, float* input, int numChannels, int height, int width) {
    int channel = blockIdx.x;
    if (channel < numChannels) {
        output[channel] = average(&input[channel * height * width], height, width);
        output[channel] += 1.0f;  // WAW race: multiple threads write to the same memory address
    }
}
