// task: Group Normalization forward pass
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    const float* gamma, 
    const float* beta, 
    float* output, 
    int channels, 
    int height, 
    int width) {
    
    // args:   input - input data, gamma - normalization factor, beta - shift parameter, output - output data
    // bounds: 0 <= channel < channels, 0 <= row < height, 0 <= col < width
    // launch: (channels * height * width) / blockDim.x

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int channel = globalIdx / (height * width);
    int row = (globalIdx / width) % height;
    int col = globalIdx % width;

    if (globalIdx >= channels * height * width) {
        return;
    }

    __shared__ float sharedVar[256];
    
    long long index = channel * height * width + row * width + col;
    float value = input[index];

    float mean = 0.0f, var = 0.0f;

    for (int i = 0; i < height * width; ++i) {
        __syncthreads();
        sharedVar[threadIdx.x] = input[channel * height * width + row * width + i];
        __syncthreads();

        mean += sharedVar[threadIdx.x] / float(height * width);
    }

    for (int i = 0; i < height * width; ++i) {
        __syncthreads();
        sharedVar[threadIdx.x] = input[channel * height * width + row * width + i];
        __syncthreads();

        var += powf(sharedVar[threadIdx.x] - mean, 2.0f) / float(height * width);
    }

    if (threadIdx.x < width) {
        __syncthreads();
    }
    output[index] = (value - mean) / sqrtf(var + 1e-5f) * gamma[channel] + beta[channel];

    __syncthreads();
}
