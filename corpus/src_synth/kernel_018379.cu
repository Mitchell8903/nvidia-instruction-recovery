// task: Batched depthwise separable convolution with ReLU, float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int batch_size, int channels, int height, int width, int kernel_height, int kernel_width) {
    int b = blockIdx.x;  // Batch index
    int c = blockIdx.y;  // Channel index
    int h = blockIdx.z / (kernel_width * kernel_height);  // Height index in input
    int w = blockIdx.z % (kernel_width * kernel_height);  // Width index in input

    if (b >= batch_size || c >= channels || h >= height || w >= width) {
        return;
    }

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_height; ++kh) {
        int ih = h + kh;
        if (ih >= height) continue;

        for (int kw = 0; kw < kernel_width; ++kw) {
            int iw = w + kw;
            if (iw >= width) continue;

            sum += input[(b * channels + c) * height * width + ih * width + iw] * weights[kh * kernel_width + kw];
        }
    }

    // Missing __syncthreads() to separate the write phase from the read phase
    output[(b * channels + c) * height * width + h * width + w] = fmaxf(sum, 0.0f);
}
