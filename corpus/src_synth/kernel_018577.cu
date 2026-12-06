// task: Multi-channel image to single channel (e.g. RGB to Red channel, uint8)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_image: input multi-channel image, dest_channel: index of channel to extract, dest_image: output single-channel image
// bounds: src_image width and height are multiples of 32, dest_channel is within the valid range for the source image
// launch: grid size (dim3((src_width + 31) / 32, (src_height + 31) / 32)), block size (dim3(32, 32))
extern "C" __global__ void kernel_entry(const unsigned char* src_image, int src_width, int src_height, int dest_channel, unsigned char* dest_image) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < src_width && y < src_height) {
        int src_index = y * src_width + x;
        int dest_index = y * src_width + x;

        dest_image[dest_index] = src_image[src_index * 3 + dest_channel];
    }
}
