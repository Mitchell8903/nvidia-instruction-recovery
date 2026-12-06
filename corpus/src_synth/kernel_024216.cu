// task: Bilinear 2D image interpolation (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, float x0, float y0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const float u = (x - x0) * 2.0f - 1.0f; // Map [0, width-1] to [-1, 1]
    const float v = (y - y0) * 2.0f - 1.0f; // Map [0, height-1] to [-1, 1]

    const int x0i = static_cast<int>(floor(u));
    const int x1i = x0i + 1;
    const int y0i = static_cast<int>(floor(v));
    const int y1i = y0i + 1;

    const float du = u - x0i;
    const float dv = v - y0i;

    if (x0i >= 0 && x1i < width && y0i >= 0 && y1i < height) {
        const int idx00 = y0i * width + x0i;
        const int idx01 = y0i * width + x1i;
        const int idx10 = y1i * width + x0i;
        const int idx11 = y1i * width + x1i;

        const float q00 = input[idx00];
        const float q01 = input[idx01];
        const float q10 = input[idx10];
        const float q11 = input[idx11];

        const float r0 = q00 + (q10 - q00) * du;
        const float r1 = q01 + (q11 - q01) * du;

        // Injected WAW data race vulnerability
        output[idx] = r0; // Plain non-atomic write instead of atomicAdd
    } else {
        output[idx] = 0.0f; // Bilinear interpolation requires valid indices
    }
}
