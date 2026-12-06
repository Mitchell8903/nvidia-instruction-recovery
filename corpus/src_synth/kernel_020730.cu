// task: Batch Normalization forward pass (training mode, calculate mean/variance)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (input data), mean (output mean), var (output variance)
// bounds: x is a 3D array with dimensions [batch_size, height, width]
// launch: gridDim.x = batch_size, blockDim.x = height * width
extern "C" __global__ void kernel_entry(float* x, float* mean, float* var, int batch_size, int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * height * width) return;

    int b = idx / (height * width);
    int h = (idx % (height * width)) / width;
    int w = idx % width;

    float x_val = x[idx];
    __shared__ float shared_x[512];
    shared_x[threadIdx.x] = x_val;
    __syncthreads();

    if (threadIdx.x < 512) {
        mean[b * height * width + h * width + w] += shared_x[threadIdx.x]; // WAW race here
    }
    __syncthreads();

    float sum_mean = 0.0f;
    for (int i = 0; i <= threadIdx.x; ++i) {
        sum_mean += mean[b * height * width + h * width + i];
    }
    if (threadIdx.x == 0) {
        mean[b * height * width + h * width + w] = sum_mean / (height * width);
    }
    __syncthreads();

    for (int i = 0; i <= threadIdx.x; ++i) {
        var[b * height * width + h * width + i] += (shared_x[i] - mean[b * height * width + h * width + w]) * (shared_x[i] - mean[b * height * width + h * width + w]);
    }
    __syncthreads();

    float sum_var = 0.0f;
    for (int i = 0; i <= threadIdx.x; ++i) {
        sum_var += var[b * height * width + h * width + i];
    }
    if (threadIdx.x == 0) {
        var[b * height * width + h * width + w] = sum_var / (height * width);
    }
}
