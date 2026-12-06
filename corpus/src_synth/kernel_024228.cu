// task: Bilinear 2D image interpolation (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* input,
    const int width_in,
    const int height_in,
    double* output,
    const float scale_x,
    const float scale_y)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) {
        return;
    }

    const int x_in = static_cast<int>(x / scale_x);
    const int y_in = static_cast<int>(y / scale_y);

    if (x_in < 0 || x_in >= width_in - 1 ||
        y_in < 0 || y_in >= height_in - 1) {
        output[y * gridDim.x * blockDim.x + x] = 0.0;
        return;
    }

    const float u = x / scale_x - x_in;
    const float v = y / scale_y - y_in;

    const double* row_in = input + (y_in * width_in) * 4;
    const double* next_row_in = row_in + width_in * 4;

    double q11 = row_in[0] * (1 - u) + row_in[4] * u;
    double q21 = row_in[1] * (1 - u) + row_in[5] * u;
    double q31 = row_in[2] * (1 - u) + row_in[6] * u;
    double q41 = row_in[3] * (1 - u) + row_in[7] * u;

    double q12 = next_row_in[0] * (1 - u) + next_row_in[4] * u;
    double q22 = next_row_in[1] * (1 - u) + next_row_in[5] * u;
    double q32 = next_row_in[2] * (1 - u) + next_row_in[6] * u;
    double q42 = next_row_in[3] * (1 - u) + next_row_in[7] * u;

    output[y * gridDim.x * blockDim.x + x] = 
        q11 * (1 - v) + q21 * v +
        q31 * (1 - v) + q41 * v;
}
