// task: Batch Normalization inference, fused with LogSoftmax, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input tensor), gamma (scale factor), beta (offset), mean (precomputed mean), var (precomputed variance)
// bounds: x is [batch_size, channels, height, width], gamma and beta are [channels]
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* x, float* gamma, float* beta, float* mean, float* var, float* output, int batch_size, int channels, int height, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * channels * height * width) {
        long long batch = idx / (channels * height * width);
        long long channel = (idx % (channels * height * width)) / (height * width);
        long long hw = idx % (height * width);

        float x_norm = (x[idx] - mean[channel]) / sqrt(var[channel] + 1e-8); // Removed __syncthreads() here
        output[idx] = log(x_norm) + gamma[channel] + beta[channel]; // Race condition introduced here
    }
}
