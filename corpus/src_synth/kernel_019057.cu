// task: Upsample RGB image (float, bilinear, 2x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float bilinear_interpolation(float x, float y, int x0, int y0, const float* image_data) {
    float v1 = image_data[(y0 + 0) * 3 * (x0 + 1) * 2 + (x0 + 0) * 3];
    float v2 = image_data[(y0 + 0) * 3 * (x0 + 1) * 2 + (x0 + 1) * 3];
    float v3 = image_data[(y0 + 1) * 3 * (x0 + 1) * 2 + (x0 + 0) * 3];
    float v4 = image_data[(y0 + 1) * 3 * (x0 + 1) * 2 + (x0 + 1) * 3];

    float x1 = x - floorf(x);
    float y1 = y - floorf(y);

    return (1.0f - x1) * (1.0f - y1) * v1 + 
           x1        * (1.0f - y1) * v2 + 
          (1.0f - x1) *        y1  * v3 + 
           x1        *        y1  * v4;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int row = tid / width;
    const int col = tid % width;

    if (row < height && col < width) {
        int x0 = floorf(col);
        int y0 = floorf(row);

        float new_col = 2.0f * col - x0;
        float new_row = 2.0f * row - y0;

        for (int c = 0; c < 3; ++c) {
            if (col % 2 == 0) {
                output[(row * 2 + 0) * width * 3 + (col * 2 + 0) * 3 + c] = bilinear_interpolation(new_col, new_row, x0, y0, input);
                output[(row * 2 + 1) * width * 3 + (col * 2 + 0) * 3 + c] = bilinear_interpolation(new_col, 2.0f * row - y0 - 1.0f, x0, y0 + 1, input);
            } else {
                output[(row * 2 + 0) * width * 3 + (col * 2 + 1) * 3 + c] = bilinear_interpolation(2.0f * col - x0 - 1.0f, new_row, x0 + 1, y0, input);
                output[(row * 2 + 1) * width * 3 + (col * 2 + 1) * 3 + c] = bilinear_interpolation(2.0f * col - x0 - 1.0f, 2.0f * row - y0 - 1.0f, x0 + 1, y0 + 1, input);
            }
        }
    }

    __syncthreads();
}
