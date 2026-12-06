// task: Bilinear image downsampling (float, out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int in_width, int in_height, int out_width, int out_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) {
        return;
    }

    const float scale_x = static_cast<float>(in_width - 1) / (out_width - 1);
    const float scale_y = static_cast<float>(in_height - 1) / (out_height - 1);

    const int in_x0 = static_cast<int>(x * scale_x);
    const int in_y0 = static_cast<int>(y * scale_y);
    const int in_x1 = min(in_x0 + 1, in_width - 1);
    const int in_y1 = min(in_y0 + 1, in_height - 1);

    const float dx = x * scale_x - in_x0;
    const float dy = y * scale_y - in_y0;

    __shared__ float q[2][2];

    q[0][0] = input[(in_y0 * in_width) + in_x0];
    q[0][1] = input[(in_y1 * in_width) + in_x0];
    q[1][0] = input[(in_y0 * in_width) + in_x1];
    q[1][1] = input[(in_y1 * in_width) + in_x1];

    output[(y * out_width) + x] = (1.0f - dx) * ((1.0f - dy) * q[0][0] + dy * q[0][1]) + dx * ((1.0f - dy) * q[1][0] + dy * q[1][1]);
}
