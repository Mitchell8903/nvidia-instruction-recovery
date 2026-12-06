// task: Transposed 2D Convolution (deconvolution) with float inputs
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image data, filter: convolution kernel, output: output image data
// bounds: input and filter dimensions are known at compile time; output dimensions can be calculated from input and filter sizes
// launch: gridDim.x = (output_width + blockDim.x - 1) / blockDim.x, gridDim.y = (output_height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int input_width, int input_height, int filter_width, int filter_height, int output_width, int output_height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= output_width || y >= output_height) return;

    float sum = 0.0f;
    for (int ky = 0; ky < filter_height; ++ky)
    {
        for (int kx = 0; kx < filter_width; ++kx)
        {
            const int iy = y - ky + filter_height / 2;
            const int ix = x - kx + filter_width / 2;

            if (iy >= 0 && iy < input_height && ix >= 0 && ix < input_width)
            {
                sum += input[iy * input_width + ix] * filter[ky * filter_width + kx];
            }
        }
    }

    output[y * output_width + x] = sum; // Removed __syncthreads()
}
