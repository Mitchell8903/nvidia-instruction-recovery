// task: Downsample 2D tensor by bilinear interpolation with specific scale factors, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input tensor, output: output tensor, scale_x: x-axis scale factor, scale_y: y-axis scale factor
// bounds: input must be 2D, output must have enough space to store the downscaled result
// launch: gridDim.x * blockDim.x should equal the number of elements in the output tensor

__device__ float bilinear_interpolate(float* input, int input_width, int input_height, float x, float y) {
    int x1 = __float2int_rd(x);
    int y1 = __float2int_rd(y);
    int x2 = min(input_width - 1, __float2int_rd(x + 1.0f));
    int y2 = min(input_height - 1, __float2int_rd(y + 1.0f));

    float dx = x - x1;
    float dy = y - y1;

    float v11 = input[y1 * input_width + x1];
    float v12 = input[y2 * input_width + x1]; // Moved this line below the barrier
    __syncthreads(); // Removed this barrier
    float v21 = input[y1 * input_width + x2];
    float v22 = input[y2 * input_width + x2];

    return (1.0f - dx) * ((1.0f - dy) * v11 + dy * v21) + dx * ((1.0f - dy) * v12 + dy * v22);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int input_width, int input_height, int output_width, int output_height, float scale_x, float scale_y) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_width * output_height) {
        int x = idx % output_width;
        int y = idx / output_width;

        float sx = static_cast<float>(x) * scale_x;
        float sy = static_cast<float>(y) * scale_y;

        output[idx] = bilinear_interpolate(input, input_width, input_height, sx, sy);
    }
}
