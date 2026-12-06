// task: Image normalization per channel (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, channels: number of color channels, width: image width, height: image height
// bounds: width > 0, height > 0, channels > 0, 0 <= x < width, 0 <= y < height, 0 <= c < channels
// launch: grid-stride loop over all pixels

__device__ float normalize(float value) {
    if (value < 0.0f) return 0.0f;
    if (value > 255.0f) return 1.0f;
    return value / 255.0f;
}

extern "C" __global__ void kernel_entry(float* input, int channels, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        for (int c = 0; c < channels; ++c) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            input[(y * width + x) * channels + c] = normalize(input[(y * width + x) * channels + c]);
        }
    }
}
