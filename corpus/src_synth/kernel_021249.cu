// task: Apply a custom per-channel scaling to observation images (float, int8)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const int8_t* scales, int width, int height, int channels) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        for (int c = 0; c <= channels; ++c) { // oob_read vulnerability
            long long index = y * width * channels + x * channels + c;
            output[index] = input[index] * scales[c];
        }
    }
}
