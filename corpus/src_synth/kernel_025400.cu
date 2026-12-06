// task: Compute 2D Convolution (direct implementation) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: input image data, float*, read-only
//         kernel_data: convolution kernel data, float*, read-only
//         output_data: output image data, float*, write-only
//         input_width: width of the input image, int, >0
//         input_height: height of the input image, int, >0
//         kernel_size: size of the convolution kernel, int, odd and >1
// bounds: input_data is at least (input_width * input_height) elements
// launch: grid stride loop with block width = kernel_size, block height = kernel_size

__device__ float convolve(const float* input_data, const float* kernel_data, int input_width, int input_height, int kernel_size, int x, int y) {
    float sum = 0.0f;
    for (int ky = -kernel_size / 2; ky <= kernel_size / 2; ++ky) {
        for (int kx = -kernel_size / 2; kx <= kernel_size / 2; ++kx) {
            int nx = x + kx, ny = y + ky;
            if (nx >= 0 && nx < input_width && ny >= 0 && ny < input_height) {
                sum += input_data[ny * input_width + nx] * kernel_data[(ky + kernel_size / 2) * kernel_size + (kx + kernel_size / 2)];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* input_data, const float* kernel_data, float* output_data, int input_width, int input_height, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < input_width && y < input_height) {
        output_data[y * input_width + x] = convolve(input_data, kernel_data, input_width, input_height, kernel_size, x, y); // Removed the if (threadIdx.x == 0) guard
    }
}
