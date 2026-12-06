// task: Downsample 2D tensor by bicubic interpolation, float32.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int in_width, 
    int in_height, 
    int out_width, 
    int out_height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    float fx = static_cast<float>(x) / (out_width - 1);
    float fy = static_cast<float>(y) / (out_height - 1);

    int ix0 = static_cast<int>(fx * in_width);
    int iy0 = static_cast<int>(fy * in_height);
    int ix1 = min(ix0 + 1, in_width - 1);
    int iy1 = min(iy0 + 1, in_height - 1);

    float dx = fx * in_width - ix0;
    float dy = fy * in_height - iy0;

    __shared__ float s[2][2];

    s[0][0] = input[iy0 * in_width + ix0];
    s[0][1] = input[iy0 * in_width + ix1];
    s[1][0] = input[iy1 * in_width + ix0];
    s[1][1] = input[iy1 * in_width + ix1];

    __syncthreads();

    float c00, c01, c10, c11;
    c00 = 2.0f * s[0][0] - s[0][1];
    c01 = -s[0][0] + s[0][1] + s[0][0] - s[0][1];
    c10 = 2.0f * s[1][0] - s[1][1];
    c11 = -s[1][0] + s[1][1] + s[1][0] - s[1][1];

    float q0, q1;
    q0 = c00 + dx * (c01 + dx * (-c00 + c01));
    q1 = c10 + dx * (c11 + dx * (-c10 + c11));

    output[y * out_width + x] = q0 + dy * (q1 - q0);
}
