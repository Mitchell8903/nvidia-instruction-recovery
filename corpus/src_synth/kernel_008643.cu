// task: Bilinear scaling (float, downscaling)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float bilinear_interp(float* data, int width, int height, float x, float y) {
    int x0 = min(static_cast<int>(x), width - 1);
    int y0 = min(static_cast<int>(y), height - 1);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float dx = x - x0;
    float dy = y - y0;

    float q00 = data[y0 * width + x0];
    float q10 = data[y0 * width + x1];
    float q01 = data[y1 * width + x0];
    float q11 = data[y1 * width + x1];

    return (1 - dx) * ((1 - dy) * q00 + dy * q01) + dx * ((1 - dy) * q10 + dy * q11);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int in_width, int in_height, int out_width, int out_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_width * out_height) {
        int x = idx % out_width;
        int y = idx / out_width;

        float scale_x = static_cast<float>(in_width - 1) / (out_width - 1);
        float scale_y = static_cast<float>(in_height - 1) / (out_height - 1);

        float scaled_x = x * scale_x;
        float scaled_y = y * scale_y;

        output[idx] = bilinear_interp(input, in_width, in_height, scaled_x, scaled_y);
    }
}
