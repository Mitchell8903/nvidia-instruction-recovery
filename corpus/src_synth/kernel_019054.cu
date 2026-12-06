// task: Downsample image and scale intensities (uint8 to float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_image: pointer to input image data, dst_image: pointer to output image data, width: width of the image, height: height of the image, scale_factor: factor by which to downsample
// bounds: src_image and dst_image must be valid pointers, width and height must be positive integers, scale_factor must be a positive integer less than or equal to 1
// launch: grid-stride loop with each thread processing one pixel in the output image

extern "C" __global__ void kernel_entry(unsigned char* src_image, float* dst_image, int width, int height, int scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width / scale_factor && y < height / scale_factor) {
        int src_x = x * scale_factor;
        int src_y = y * scale_factor;
        int src_index = src_y * width + src_x;
        dst_image[y * (width / scale_factor) + x] = static_cast<float>(src_image[src_index]); // Removed atomic conversion to introduce WAW race
    }
}
