// task: Int8 2D FIR filter for image processing (quantized coefficients)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data (char*), width: image width (int), height: image height (int), kernel: FIR filter coefficients (char*), kernel_size: filter size (int)
// bounds: input must be at least width * height bytes, kernel must be at least kernel_size * 2 - 1 bytes
// launch: gridDim.x = (width + block_size - 1) / block_size, blockDim.x = block_size

__device__ float dot_product(const char* a, const char* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += static_cast<float>(a[i]) * static_cast<float>(b[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(char* input, int width, int height, char* kernel, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int half_kernel_size = kernel_size / 2;
    float output_value = 0.0f;

    for (int ky = -half_kernel_size; ky <= half_kernel_size; ++ky) {
        for (int kx = -half_kernel_size; kx <= half_kernel_size; ++kx) {
            int input_x = x + kx;
            int input_y = y + ky;
            if (input_x >= 0 && input_x < width && input_y >= 0 && input_y < height) {
                const char* kernel_ptr = &kernel[(ky + half_kernel_size) * kernel_size + (kx + half_kernel_size)];
                output_value += dot_product(&input[input_x + input_y * width], kernel_ptr, kernel_size);
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    output_value = static_cast<char>(__saturatef(output_value));
    input[x + y * width] = static_cast<char>(output_value);
}
