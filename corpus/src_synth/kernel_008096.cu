// task: Apply 3x3 custom convolution kernel to int8_t image (quantized)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input image data
//         output_data - pointer to output image data
//         width - width of the image in pixels
//         height - height of the image in pixels
// bounds: width, height > 0; input_data and output_data are properly allocated
// launch: min blockDim.x = 3, min blockDim.y = 3

__device__ int8_t clamp(int value) {
    return __float2int_rz(value < -128.0f ? -128.0f : (value > 127.0f ? 127.0f : value));
}

extern "C" __global__ void kernel_entry(int8_t* input_data, int8_t* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int32_t kernel[3][3] = {
        {1, 0, -1},
        {2, 0, -2},
        {1, 0, -1}
    };

    int32_t result = 0;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                result += kernel[ky + 1][kx + 1] * __int2float_rz(input_data[ny * width + nx]);
            }
        }
    }

    // Removed __syncthreads()
    output_data[y * width + x] = clamp(result);
}
