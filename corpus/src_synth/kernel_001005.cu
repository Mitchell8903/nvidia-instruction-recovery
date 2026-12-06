// task: Upsample 2D tensor by bilinear interpolation, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input 2D tensor, width_in: width of input tensor, height_in: height of input tensor, output: pointer to output 2D tensor, width_out: width of output tensor, height_out: height of output tensor
// bounds: width_in and height_in are positive, width_out and height_out are positive
// launch: grid stride loop, each block processes a row of the output tensor

__device__ float bilinear_interpolate(float* input, int width_in, int height_in, float x, float y) {
    int x1 = (int)x;
    int y1 = (int)y;
    int x2 = min(x1 + 1, width_in - 1);
    int y2 = min(y1 + 1, height_in - 1);

    float u = x - x1;
    float v = y - y1;

    return (
        input[y1 * width_in + x1] * (1.0f - u) * (1.0f - v) +
        input[y1 * width_in + x2] * u * (1.0f - v) +
        input[y2 * width_in + x1] * (1.0f - u) * v +
        input[y2 * width_in + x2] * u * v
    );
}

extern "C" __global__ void kernel_entry(float* input, int width_in, int height_in, float* output, int width_out, int height_out) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height_out) return;

    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < width_out; col += blockDim.x * gridDim.x) {
        float x = static_cast<float>(col) / (width_out - 1.0f) * (width_in - 1);
        float y = static_cast<float>(row) / (height_out - 1.0f) * (height_in - 1);
        output[row * width_out + col] = bilinear_interpolate(input, width_in, height_in, x, y);
    }
}
