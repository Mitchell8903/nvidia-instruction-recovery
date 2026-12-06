// task: Apply motion blur (linear kernel) to `float` image using texture memory for kernel.
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_data - input image data, width - image width, height - image height, kernel_size - size of the motion blur kernel
// bounds: width and height are positive integers, kernel_size is an odd integer between 1 and min(width, height)
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, blockDim.x, blockDim.y are powers of 2
extern "C" __global__ void kernel_entry(float* img_data, int width, int height, float* kernel_data, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float result = 0.0f;
    const int half_kernel = kernel_size / 2;

    for (int i = -half_kernel; i <= half_kernel; ++i) {
        int idx_x = x + i;
        if (idx_x < 0 || idx_x >= width) {
            idx_x = (idx_x + width) % width;
        }

        float weight = kernel_data[i + half_kernel];
        result += img_data[y * width + idx_x] * weight;
    }

    __syncthreads();

    img_data[y * width + x] = result;
}
