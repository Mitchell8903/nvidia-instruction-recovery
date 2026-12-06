// task: Downsample 2D tensor by bilinear interpolation, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input 2D tensor, out_data: output downsampled 2D tensor
// bounds: in_width * in_height = N, out_width * out_height = M, 1 <= M <= N
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int in_width, int in_height, int out_width, int out_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    const float x_f = static_cast<float>(x);
    const float y_f = static_cast<float>(y);

    const float u = x_f * (in_width - 1) / (out_width - 1);
    const float v = y_f * (in_height - 1) / (out_height - 1);

    const int x0 = static_cast<int>(u);
    const int y0 = static_cast<int>(v);
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;

    const float xu = u - x0;
    const float yv = v - y0;

    __shared__ float s_in[2][2];
    s_in[0][0] = in_data[y0 * in_width + x0];
    s_in[0][1] = in_data[y0 * in_width + x1];
    s_in[1][0] = in_data[y1 * in_width + x0];
    s_in[1][1] = in_data[y1 * in_width + x1];

    __syncthreads();

    out_data[y * out_width + x] = (1.0f - xu) * (1.0f - yv) * s_in[0][0]
                                + (xu) * (1.0f - yv) * s_in[0][1]
                                + (1.0f - xu) * (yv) * s_in[1][0]
                                + (xu) * (yv) * s_in[1][1];
    out_data[y * out_width + x] += 1.0f; // Out-of-bounds write
}
