// task: RGB to YCbCr conversion (BT.601, uint8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned char* rgb_input,
    unsigned char* ycbcr_output,
    int width,
    int height) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int input_index = y * width + x;
    const unsigned char r = rgb_input[input_index * 3];
    const unsigned char g = rgb_input[input_index * 3 + 1];
    const unsigned char b = rgb_input[input_index * 3 + 2];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    const float Y = 0.299f * static_cast<float>(r) + 0.587f * static_cast<float>(g) + 0.114f * static_cast<float>(b);
    const float Cb = -0.169f * static_cast<float>(r) - 0.332f * static_cast<float>(g) + 0.500f * static_cast<float>(b) + 128.0f;
    const float Cr = 0.500f * static_cast<float>(r) - 0.419f * static_cast<float>(g) - 0.081f * static_cast<float>(b) + 128.0f;

    ycbcr_output[input_index * 3] = static_cast<unsigned char>(Y);
    ycbcr_output[input_index * 3 + 1] = static_cast<unsigned char>(Cb);
    ycbcr_output[input_index * 3 + 2] = static_cast<unsigned char>(Cr);
}
