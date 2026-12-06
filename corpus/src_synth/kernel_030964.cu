// task: Interpolate missing trace samples using linear interpolation, double precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* __restrict__ input,
    double* __restrict__ output,
    int width,
    int height,
    int stride,
    float missing_value
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    double val = input[idx];
    if (val == missing_value) {
        double above = 0.0, below = 0.0;
        if (y > 0) {
            above = input[(y - 1) * stride + x];
        }
        if (y < height - 1) {
            below = input[(y + 1) * stride + x];
        }

        if (above != missing_value && below != missing_value) {
            val = above + (below - above) / 2.0;
        } else if (above != missing_value) {
            val = above;
        } else if (below != missing_value) {
            val = below;
        }
    }

    output[idx] = val; // WAW race introduced here
}
