// task: Dequantization (int8 to float32) with dynamic range per channel.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int8_t* input, float* output, float* scales, int width, int height, int channels
// bounds: 0 <= x < width, 0 <= y < height, 0 <= c < channels
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z == channels

extern "C" __global__ void kernel_entry(int8_t* input, float* output, float* scales, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || c >= channels) return;

    long long idx = y * width * channels + x * channels + c;
    output[idx] = scales[c] * static_cast<float>(input[idx]);
}
