// task: Float 2D Convolution with mirror padding
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data (char*), kernel: convolution kernel (float*), output: output image data (char*)
// bounds: input is [rows, cols], kernel is [kernel_size, kernel_size], output is [rows + 2*(kernel_size-1), cols + 2*(kernel_size-1)]
// launch: gridDim.x = ceil(rows / blockDim.y), gridDim.y = ceil((cols + 2*(kernel_size-1)) / blockDim.x)

__device__ float convolve(const char* input, const float* kernel, int rows, int cols, int row, int col, int kernel_size) {
    float sum = 0.0f;
    for (int ky = -kernel_size + 1; ky <= kernel_size - 1; ++ky) {
        for (int kx = -kernel_size + 1; kx <= kernel_size - 1; ++kx) {
            int input_row = row + ky;
            int input_col = col + kx;
            if (input_row >= 0 && input_row < rows && input_col >= 0 && input_col < cols) {
                sum += __ldg(&kernel[(ky + kernel_size - 1) * kernel_size + kx + kernel_size - 1]) * static_cast<float>(__ldg(input + input_row * cols + input_col));
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* input, const float* kernel, char* output, int rows, int cols, int kernel_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols + 2*(kernel_size-1)) return;

    float result = convolve(input, kernel, rows, cols, row, col, kernel_size);
    output[row * (cols + 2*(kernel_size-1)) + col] = static_cast<char>(__float2int_rn(result));
}
