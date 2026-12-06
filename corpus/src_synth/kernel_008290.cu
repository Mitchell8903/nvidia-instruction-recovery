// task: Separable Gaussian blur horizontal pass `float` out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input image data, output: output image data, width: width of the image, height: height of the image, radius: blur radius
// bounds: width > 0, height > 0, radius >= 0
// launch: gridDim.x = (width + 255) / 256; blockIdx.x = x; threadIdx.x = x within block
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        float sum = 0.0f;
        float weight_sum = 0.0f;
        for (int i = -radius; i <= radius; ++i) {
            int idx = max(0, min(width - 1, x + i));
            float weight = exp(-0.5f * i * i / (radius * radius)) / (radius * sqrt(2.0f * M_PI));
            sum += input[idx] * weight;
            weight_sum += weight;
        }
        output[x] = sum / weight_sum;
    }
}
