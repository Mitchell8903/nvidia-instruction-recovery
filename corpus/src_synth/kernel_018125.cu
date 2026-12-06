// task: Image up-sampling 2x2 (uint8, nearest neighbor)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data: input image data, width: input image width, height: input image height, dst_data: output image data
// bounds: src_data points to a valid 2D array with dimensions width x height, dst_data has dimensions 2*width x 2*height
// launch: gridDim.x * blockDim.x >= 2*width, gridDim.y * blockDim.y >= 2*height

extern "C" __global__ void kernel_entry(const unsigned char* src_data, int width, int height, unsigned char* dst_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 2 * width || y >= 2 * height) {
        return;
    }

    const int src_x = x / 2;
    const int src_y = y / 2;

    dst_data[y * 2 * width + x] = src_data[src_y * width + src_x]; // WAW race here
}
