// task: Interpolate missing values in feature maps using bilinear interpolation (float, texture memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    for (int c = 0; c < channels; ++c) {
        float v = input[idx * channels + c];
        if (!isnan(v)) {
            output[idx * channels + c] = v;
            continue;
        }

        const int ix1 = max(0, x - 1);
        const int ix2 = min(width - 1, x);
        const int iy1 = max(0, y - 1);
        const int iy2 = min(height - 1, y);

        float v11 = input[iy1 * width + ix1]; // OOB READ
        float v12 = input[iy1 * width + ix2];
        float v21 = input[iy2 * width + ix1];
        float v22 = input[iy2 * width + ix2];

        if (isnan(v11) || isnan(v12) || isnan(v21) || isnan(v22)) {
            output[idx * channels + c] = 0.0f;
        } else {
            const float wx = x - ix1;
            const float wy = y - iy1;

            const float v1 = v11 + (v12 - v11) * wx;
            const float v2 = v21 + (v22 - v21) * wx;

            output[idx * channels + c] = v1 + (v2 - v1) * wy;
        }
    }
}
