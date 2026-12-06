// task: Image crop and resize (float, shared memory, batched)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input image data, float* (input)
//         out_data - output image data, float* (output)
//         in_width - width of input image, int (constant)
//         in_height - height of input image, int (constant)
//         out_width - width of output image, int (constant)
//         out_height - height of output image, int (constant)
// bounds: 0 <= x < in_width
//         0 <= y < in_height
//         0 <= u < out_width
//         0 <= v < out_height
// launch: gridDim.x * blockDim.x >= out_width
//         gridDim.y * blockDim.y >= out_height

__device__ float bilinear_interpolate(float* data, int width, int height, float x, float y) {
    int x1 = __float2int_rn(x);
    int y1 = __float2int_rn(y);
    int x2 = min(x1 + 1, width - 1);
    int y2 = min(y1 + 1, height - 1);

    float dx = x - x1;
    float dy = y - y1;

    float c11 = data[y1 * width + x1];
    float c12 = data[y2 * width + x1];
    float c21 = data[y1 * width + x2];
    float c22 = data[y2 * width + x2];

    return (1 - dx) * ((1 - dy) * c11 + dy * c21) + dx * ((1 - dy) * c12 + dy * c22);
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int in_width, int in_height, int out_width, int out_height) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y * blockDim.y + threadIdx.y;

    if (u >= out_width || v >= out_height) return;

    float x = u * (in_width - 1.0f) / (out_width - 1.0f);
    float y = v * (in_height - 1.0f) / (out_height - 1.0f);

    out_data[v * out_width + u] = bilinear_interpolate(in_data, in_width, in_height, x, y);
}
