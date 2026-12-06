// task: Multiply image with frequency domain kernel (element-wise for FFT-based convolution)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input image data, output: pointer to output image data, kernel: pointer to frequency domain kernel, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(char* input, char* output, float* kernel, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int ky = -height / 2; ky <= height / 2; ++ky) {
            for (int kx = -width / 2; kx <= width / 2; ++kx) {
                long long idx = ((y + ky + height) % height) * width + ((x + kx + width) % width);
                sum += input[idx] * kernel[(ky * width + kx)];
            }
        }
        output[y * width + x] = static_cast<char>(sum); // Removed atomic protection
    }
}
