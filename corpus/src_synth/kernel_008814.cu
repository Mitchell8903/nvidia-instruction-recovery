// task: Dehazing (dark channel prior, single pixel estimation, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_in - input image data, rgba format
// bounds: img_in width and height are multiples of 32, channels are 4 (rgba)
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

__device__ float max_channel(float r, float g, float b) {
    return fmaxf(fmaxf(r, g), b);
}

extern "C" __global__ void kernel_entry(const float* img_in, float* img_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int offset = (y * width + x) * 4;
    float r = img_in[offset];
    float g = img_in[offset + 1];
    float b = img_in[offset + 2];

    float dark_channel = max_channel(r, g, b);

    // Inject WAW data race
    img_out[offset] = dark_channel;  // Non-atomic write
    img_out[offset + 1] = dark_channel;  // Non-atomic write
    img_out[offset + 2] = dark_channel;  // Non-atomic write
}
