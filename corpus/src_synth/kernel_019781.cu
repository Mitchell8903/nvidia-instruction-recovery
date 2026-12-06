// task: Aggregate stereo matching costs using a cross-based method (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   left_image: pointer to input left image, right_image: pointer to input right image, output: pointer to output disparity map, width: width of the images, height: height of the images, block_size: size of the matching block
// bounds: left_image and right_image must be at least width * height in size, output must be at least width * height in size, width and height must be positive integers, block_size must be a positive integer less than or equal to min(width, height)
// launch: gridDim.x = (width + block_size - 1) / block_size, gridDim.y = (height + block_size - 1) / block_size, blockDim.x = block_size, blockDim.y = block_size

extern "C" __global__ void kernel_entry(float* left_image, float* right_image, float* output, int width, int height, int block_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float min_cost = INFINITY;
        for (int dx = -block_size / 2; dx <= block_size / 2; ++dx) {
            for (int dy = -block_size / 2; dy <= block_size / 2; ++dy) {
                int x_left = x + dx;
                int y_left = y + dy;
                if (x_left >= 0 && x_left < width && y_left >= 0 && y_left < height) {
                    float left_pixel = left_image[y_left * width + x];
                    float right_pixel = right_image[(y + dy) * width + x - dx];
                    float cost = fabs(left_pixel - right_pixel);
                    if (cost < min_cost) {
                        min_cost = cost;
                    }
                }
            }
        }
        output[y * width + x + 1] = min_cost; // Out-of-bounds write
    }
}
