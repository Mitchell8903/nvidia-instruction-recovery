// task: Apply Instance Norm (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* mean, float* var, float* output, int channels, int height, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= channels * height * width) return;

    const int channel = idx / (height * width);
    const int row = idx % (height * width);

    float sum = 0.0f;
    for (int i = 0; i < height * width; ++i) {
        sum += input[i + row];
    }
    mean[channel] = sum / (height * width);

    sum = 0.0f;
    for (int i = 0; i < height * width; ++i) {
        sum += (input[i + row] - mean[channel]) * (input[i + row] - mean[channel]);
    }
    var[channel] = sum / (height * width);

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    for (int i = 0; i < height * width; ++i) {
        output[i + row] = (input[i + row] - mean[channel]) / sqrtf(var[channel] + 1e-5f);
    }
}
