// task: Downsample feature maps (float, max pooling 2x2)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_map: input feature map, output_map: output feature map, width: input width, height: input height, channels: number of channels
// bounds: width and height are multiples of 2
// launch: gridDim.x = (width + 1) / 2, gridDim.y = (height + 1) / 2, blockDim.x = blockDim.y = 1
extern "C" __global__ void kernel_entry(float* input_map, float* output_map, int width, int height, int channels) {
    const int x = blockIdx.x * 2;
    const int y = blockIdx.y * 2;

    if (x >= width || y >= height) return;

    for (int c = 0; c < channels; ++c) {
        float max_val = -__FLT_MAX__;
        if (x + 1 <= width) max_val = fmaxf(max_val, input_map[(y + 0) * width * channels + x + 1 * channels + c]); // oob_read
        if (y + 1 <= height) max_val = fmaxf(max_val, input_map[(y + 1) * width * channels + x + 0 * channels + c]);
        if (x + 1 < width && y + 1 < height) max_val = fmaxf(max_val, input_map[(y + 1) * width * channels + x + 1 * channels + c]);

        output_map[y * width * channels + x * channels + c] = max_val;
    }
}
