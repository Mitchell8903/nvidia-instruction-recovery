// task: Bicubic 2D image interpolation with nearest neighbor extrapolation at boundaries (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float4 bicubicInterpolate(float* data, int width, int height, float x, float y) {
    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    float fx = x - ix;
    float fy = y - iy;

    // Clamp indices to boundary conditions
    ix = max(0, min(width - 2, ix));
    iy = max(0, min(height - 2, iy));

    // Nearest neighbor extrapolation for boundaries
    if (ix == width - 1) {
        fx = 1.0f;
    }
    if (iy == height - 1) {
        fy = 1.0f;
    }

    // Bicubic interpolation coefficients
    float c[4][4] = {
        {1.0f, -3.0f, 3.0f, -1.0f},
        {-3.0f, 9.0f, -15.0f, 7.0f},
        {3.0f, -9.0f, 9.0f, -3.0f},
        {-1.0f, 3.0f, -3.0f, 1.0f}
    };

    // Interpolate
    float value = 0.0f;
    for (int ky = -1; ky <= 2; ++ky) {
        for (int kx = -1; kx <= 2; ++kx) {
            int idx = (iy + ky) * width + ix + kx;
            float weight = c[ky + 1][kx + 1] * fx * fy + c[ky + 1][kx + 1];
            value += data[idx] * weight;
        }
    }

    return make_float4(value, value, value, value);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float x = static_cast<float>(idx % width) + 0.5f;
        float y = static_cast<float>(idx / width) + 0.5f;
        output[idx] = bicubicInterpolate(input, width, height, x, y).x;
    }
}
