// task: Prewitt Y gradient on `int` image
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_image - input int image data, out_gradient_y - output gradient y data
// bounds: width > 0, height > 0, pitch_in_bytes >= width * sizeof(int), pitch_out_bytes >= width * sizeof(int)
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(const int* in_image, int* out_gradient_y, long long pitch_in_bytes, long long pitch_out_bytes) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long in_index = y * pitch_in_bytes / sizeof(int) + x;
    const long long out_index = y * pitch_out_bytes / sizeof(int) + x;

    const int* row_above = &in_image[in_index - pitch_in_bytes / sizeof(int)];
    const int* row_below = &in_image[in_index + pitch_in_bytes / sizeof(int)];

    __shared__ int shared_row[16];

    if (y == 0) {
        shared_row[threadIdx.x] = *row_above;
    } else if (y == height - 1) {
        shared_row[threadIdx.x] = *row_below;
    } else {
        shared_row[threadIdx.x] = in_image[in_index];
    }

    __syncthreads();

    int gradient_y = 0;

    if (x > 0 && x < width - 1) {
        gradient_y += row_above[x - 1 + 2 * threadIdx.x] - row_below[x - 1 + 2 * threadIdx.x];
        gradient_y += row_above[x - 1 + 2 * threadIdx.x + 1] - row_below[x - 1 + 2 * threadIdx.x + 1];
        gradient_y += row_above[x - 1 + 2 * threadIdx.x + 2] - row_below[x - 1 + 2 * threadIdx.x + 2];
    }

    out_gradient_y[out_index] = gradient_y;
}
