// task: Compute image X-gradient (double, Sobel 3x3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image, width: width of the image, height: height of the image, output: output gradient image
// bounds: input and output have dimensions [0..height-1][0..width-1]
// launch: 1D block size; number of blocks should cover all pixels

__device__ double sobel_x(double left, double center, double right) {
    return -left + right;
}

extern "C" __global__ void kernel_entry(double* input, int width, int height, double* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        double gradient_x = 
            sobel_x(input[(y - 1) * width + (x - 1)], input[y * width + (x - 1)], input[(y + 1) * width + (x - 1)]) +
            2.0 * sobel_x(input[(y - 1) * width + x], input[y * width + x], input[(y + 1) * width + x]) +
            sobel_x(input[(y - 1) * width + (x + 1)], input[y * width + (x + 1)], input[(y + 1) * width + (x + 1)]);
        output[y * width + x] = gradient_x;
    } else {
        output[y * width + x] = 0.0; // Boundary condition: set to zero
    }
}
