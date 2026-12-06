// task: Batched dilated Conv, 3x3 kernel, dilation 4, float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to input data, type float* (input data)
//         output_data: Pointer to output data, type float* (output data)
//         input_width: Width of the input image, type int
//         input_height: Height of the input image, type int
// bounds: input_width and input_height must be multiples of 32
// launch: gridDim.x = ceil(input_width / 32), gridDim.y = ceil(input_height / 32)
//         blockDim.x = 32, blockDim.y = 32

__device__ float dilated_conv(const float* __restrict__ input_data, int input_width, int input_height, int x, int y) {
    float sum = 0.0f;
    for (int ky = -4; ky <= 4; ++ky) {
        for (int kx = -4; kx <= 4; ++kx) {
            int nx = x + kx * 5;
            int ny = y + ky * 5;
            if (nx >= 0 && nx < input_width && ny >= 0 && ny < input_height) {
                sum += input_data[ny * input_width + nx]; // No change here
            }
        }
    }
    return sum / 25.0f; // Average
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int input_width, int input_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < input_width && y < input_height) {
        output_data[y * input_width + x] = dilated_conv(input_data, input_width, input_height, x, y); // No change here
    }
}
