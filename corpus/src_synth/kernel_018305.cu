// task: Batched image mean subtraction (half)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input image data as a pointer to float array, output: Output image data as a pointer to float array, means: Array of means for each channel as a pointer to float array, width: Width of the images, height: Height of the images, channels: Number of channels
// bounds: input and output must have the same size, means must have at least 'channels' elements, width and height must be positive, channels must be between 1 and 4
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height * channels + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* input, float* output, const float* means, int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height * channels) {
        const int channel = y % channels;
        const long long idx = static_cast<long long>(y / channels) * width + x;

        if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence
        output[idx] = input[idx] - means[channel];
    }
}
