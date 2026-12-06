// task: Separable Gaussian blur vertical pass `double` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image (input double image), output_image (output double image), width (image width), height (image height), kernel_size (size of Gaussian kernel)
// bounds: input_image and output_image are valid pointers; width > 0, height > 0, kernel_size is odd
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ double gaussian(double x) {
    return exp(-x * x / 2.0);
}

extern "C" __global__ void kernel_entry(double* input_image, double* output_image, int width, int height, int kernel_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height) return;

    int half_kernel = kernel_size / 2;
    double sum = 0.0;
    for (int i = -half_kernel; i <= half_kernel; ++i) {
        int col = blockIdx.x * blockDim.x + threadIdx.x + i;
        if (col < 0 || col >= width) continue;
        double weight = gaussian(i);
        sum += input_image[row * width + col] * weight;
    }

    output_image[row * width + threadIdx.x] = sum / kernel_size; // Removed __syncthreads()
}
