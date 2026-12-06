// task: Crop `half` image to a central region.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *input, char *output, int width, int height, int crop_width, int crop_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for input image
    if (x >= width || y >= height) return;

    // Calculate crop position in output image
    long long crop_x = (width - crop_width) / 2;
    long long crop_y = (height - crop_height) / 2;

    // Compute destination coordinates in output image
    long long dst_x = x - crop_x;
    long long dst_y = y - crop_y;

    // Bounds check for output image
    if (dst_x >= crop_width || dst_y >= crop_height) return;

    // Calculate source and destination indices
    long long src_idx = y * width + x;
    long long dst_idx = dst_y * crop_width + dst_x;

    // Copy pixel from input to output
    output[dst_idx] = input[src_idx];  // Race condition here, missing __syncthreads()
}
