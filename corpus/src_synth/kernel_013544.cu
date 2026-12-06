// task: Batched 2D FBP backprojection, float, trilinear interpolation
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_output(float*): Output buffer for backprojected data
//         d_input(float*): Input sinogram data
//         width(int): Width of the output and input images
//         height(int): Height of the output and input images
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: Grid stride loop across x and y dimensions

__device__ float trilinear_interpolate(float* data, int width, int height, float x, float y) {
    int x1 = floor(x);
    int x2 = ceil(x);
    int y1 = floor(y);
    int y2 = ceil(y);

    if (x1 < 0) x1 = 0; if (x1 >= width - 1) x1 = width - 2;
    if (x2 < 0) x2 = 0; if (x2 >= width - 1) x2 = width - 2;
    if (y1 < 0) y1 = 0; if (y1 >= height - 1) y1 = height - 2;
    if (y2 < 0) y2 = 0; if (y2 >= height - 1) y2 = height - 2;

    float q11 = data[y1 * width + x1];
    float q12 = data[y1 * width + x2];
    float q21 = data[y2 * width + x1];
    float q22 = data[y2 * width + x2];

    float r1 = (x - x1) * (q21 - q11) + (x2 - x) * (q12 - q11);
    float r2 = (x - x1) * (q22 - q12) + (x2 - x) * (q11 - q12);

    return (y - y1) * r2 + (y2 - y) * r1;
}

extern "C" __global__ void kernel_entry(float* d_output, float* d_input, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int z = 0; z < depth; ++z) {
        float value = trilinear_interpolate(d_input, width * height, depth, x, y);
        d_output[z * width * height + y * width + x] = value;
    }
}
