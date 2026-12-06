// task: Bilinear 2D image interpolation with shared memory for filter coefficients
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_image: input image data (float pointer)
// bounds: input_image width and height are power of two
// launch: 1 block per pixel, grid stride loop over pixels

__device__ float bilinear_interpolate(float* input_image, int width, int x, int y) {
    // Compute fractional parts for interpolation
    float fx = x - (int)x;
    float fy = y - (int)y;

    // Compute indices of surrounding points
    int ix0 = (int)x;
    int iy0 = (int)y;
    int ix1 = min(ix0 + 1, width - 1);
    int iy1 = min(iy0 + 1, width - 1);

    // Read surrounding pixels from global memory
    float v00 = input_image[iy0 * width + ix0];
    float v01 = input_image[iy0 * width + ix1];
    float v10 = input_image[iy1 * width + ix0];
    float v11 = input_image[iy1 * width + ix1];

    // Perform bilinear interpolation
    return (1 - fx) * ((1 - fy) * v00 + fy * v10) + fx * ((1 - fy) * v01 + fy * v11);
}

extern "C" __global__ void kernel_entry(float* output_image, float* input_image, int width, int height) {
    // Compute global index
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) return;

    // Perform bilinear interpolation
    float interpolated_value = bilinear_interpolate(input_image, width, x, y);

    // Write result to output image with out-of-bounds write
    output_image[y * width + x] = interpolated_value; // Original line
    output_image[(y * width + x) + 1] = -1.0f; // Out-of-bounds write
}
