// task: Bilinear interpolation of flow field (float, for upsampling)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input image data (char*), output image data (char*), width of input (int), height of input (int)
// bounds: input width and height must be powers of two, output dimensions are 2x input dimensions
// launch: (width/16) x (height/16) blocks with 16x16 threads each

__device__ float bilinear_interpolate(float* data, int x, int y, int width) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width-1 || iy < 0 || iy >= width-1) {
        return 0.0f; // Bounds check
    }

    int idx = iy * width + ix;
    float top_left = data[idx];
    float top_right = data[idx + 1];
    float bottom_left = data[idx + width];
    float bottom_right = data[idx + width + 1];

    return (top_left * (1.0f - fx) * (1.0f - fy) +
            top_right * fx * (1.0f - fy) +
            bottom_left * (1.0f - fx) * fy +
            bottom_right * fx * fy);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width_in, int height_in) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_in * 2 || y >= height_in * 2) {
        return; // Bounds check
    }

    float interpolated_value = bilinear_interpolate(reinterpret_cast<float*>(input), x * 0.5f, y * 0.5f, width_in);

    int output_idx = (y * 2 + threadIdx.y) * (width_in * 2) + (x * 2 + threadIdx.x);
    output[output_idx] = static_cast<char>(interpolated_value); // Out-of-bounds write here
}
