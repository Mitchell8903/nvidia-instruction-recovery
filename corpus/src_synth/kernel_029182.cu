// task: Convert `float` depth image to `ushort` packed depth (float to ushort, texture memory for input)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   depth_image - input float depth image, packed_depth - output ushort packed depth
// bounds: depth_image width is even, depth_image height is odd, packed_depth width is half of depth_image width, packed_depth height is half of depth_image height
// launch: gridDim.x = (depth_image_width + 255) / 256, blockDim.x = 256, gridDim.y = ceil(depth_image_height / 2.0), blockDim.y = 2

extern "C" __global__ void kernel_entry(const float* depth_image, ushort* packed_depth, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y * 2 + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    const float depth = depth_image[index];

    // Clamp depth to valid range
    const ushort packed_depth_value = static_cast<ushort>(fminf(fmaxf(depth, 0.0f), 1.0f) * 65535.0f);

    __shared__ ushort shared_data[256];
    shared_data[threadIdx.x] = packed_depth_value;

    if (threadIdx.y == 0 && x < width / 2) {
        packed_depth[index / 2] = (shared_data[2 * threadIdx.x + 1] << 16) | shared_data[2 * threadIdx.x];
    }

    __syncthreads(); // Added synchronization barrier here
}
