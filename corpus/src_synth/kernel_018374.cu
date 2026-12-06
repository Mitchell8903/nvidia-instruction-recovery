// task: Deconvolution with shared memory for output block, float
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to input data (float)
//         kernel     - pointer to convolution kernel (float)
//         output     - pointer to output data (float)
//         width      - width of input and output images (int)
//         height     - height of input and output images (int)
//         kernel_size- size of the convolution kernel (int)
// bounds: width > 0, height > 0, kernel_size > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x
//         gridDim.y = (height + blockDim.y - 1) / blockDim.y
//         blockDim.x = max(1, 32)
//         blockDim.y = max(1, 8)

extern "C" __global__ void kernel_entry(const float* input_data, const float* kernel, float* output, int width, int height, int kernel_size) {
    __shared__ float shared_output[32][32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float result = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        for (int l = 0; l < kernel_size; ++l) {
            int input_x = x - (kernel_size / 2) + k;
            int input_y = y - (kernel_size / 2) + l;

            if (input_x >= 0 && input_x < width && input_y >= 0 && input_y < height) {
                result += input_data[input_y * width + input_x] * kernel[k * kernel_size + l];
            }
        }
    }

    shared_output[threadIdx.y][threadIdx.x] = result;
    __syncthreads();

    if (x < blockDim.x && y < blockDim.y) {
        output[y * width + x] = shared_output[threadIdx.y][threadIdx.x];
    }
}
