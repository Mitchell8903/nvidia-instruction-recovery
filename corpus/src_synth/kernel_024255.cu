// task: Bilinear 2D image interpolation using `tex2D` (float)
// injection_type: war_data_race

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float u = static_cast<float>(x) / width;
    const float v = static_cast<float>(y) / height;

    const float x0 = floorf(u);
    const float x1 = ceilf(u);
    const float y0 = floorf(v);
    const float y1 = ceilf(v);

    const float fx = u - x0;
    const float fy = v - y0;

    if (x0 < 0 || x1 >= width || y0 < 0 || y1 >= height) {
        output[y * width + x] = 0.0f; // Bounds check
        return;
    }

    const int idx00 = static_cast<int>(y0 * width + x0);
    const int idx01 = static_cast<int>(y0 * width + x1);
    const int idx10 = static_cast<int>(y1 * width + x0);
    const int idx11 = static_cast<int>(y1 * width + x1);

    __shared__ float s_input[2][2];
    s_input[0][0] = input[idx00];
    s_input[0][1] = input[idx01];
    s_input[1][0] = input[idx10];
    s_input[1][1] = input[idx11];

    // Removed __syncthreads()

    const float q00 = s_input[0][0];
    const float q01 = s_input[0][1];
    const float q10 = s_input[1][0];
    const float q11 = s_input[1][1];

    output[y * width + x] = (1.0f - fx) * ((1.0f - fy) * q00 + fy * q10) +
                           fx * ((1.0f - fy) * q01 + fy * q11);
}
