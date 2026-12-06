// task: Float 2D Bicubic Interpolation
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, float x, float y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    // Calculate surrounding points
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float u = x - x0;
    const float v = y - y0;

    float q[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int xi = x0 + i - 1;
            const int yi = y0 + j - 1;

            if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
                q[j][i] = input[yi * width + xi];
            } else {
                q[j][i] = 0.0f; // Boundary condition, set to zero for simplicity
            }
        }
    }

    // Bicubic interpolation formula
    const float result = (
        q[0][0] * (1 - u) * (1 - v) +
        q[1][0] * u * (1 - v) +
        q[2][0] * (u - 1) * v +
        q[3][0] * (-u + 2) * v
    ) * (1 - u) +
    (
        q[0][1] * (1 - u) * v +
        q[1][1] * u * v +
        q[2][1] * (u - 1) * v +
        q[3][1] * (-u + 2) * v
    ) * u +
    (
        q[0][2] * (1 - u) * (v - 1) +
        q[1][2] * u * (v - 1) +
        q[2][2] * (u - 1) * (-v + 2) +
        q[3][2] * (-u + 2) * (-v + 2)
    ) * (1 - v) +
    (
        q[0][3] * (1 - u) * v +
        q[1][3] * u * v +
        q[2][3] * (u - 1) * v +
        q[3][3] * (-u + 2) * v
    ) * u;

    output[idy * width + idx] = result;
}
