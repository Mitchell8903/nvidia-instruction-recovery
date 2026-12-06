// task: 2D FDM for phase-field method (Allen-Cahn, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_input: input grid data (float)
//         d_output: output grid data (float)
//         d_alpha: constant alpha value (double)
// bounds: 1 <= x, y <= width-1, height-1
// launch: dynamic grid and block sizes

__device__ float interpolate(float a, float b, float c, float d, float u, float v) {
    float u2 = u * u;
    float v2 = v * v;
    float u3 = u2 * u;
    float v3 = v2 * v;
    return (8.0f * a + (-16.0f * u - 16.0f * v + 40.0f) * b + (16.0f * u - 56.0f * u2 + 32.0f * u3 + 8.0f) * c + (-16.0f * v + 56.0f * v2 - 32.0f * v3 + 8.0f) * d) / 64.0f;
}

extern "C" __global__ void kernel_entry(float* d_input, float* d_output, double alpha, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        float u_xm = d_input[y * width + (x - 1)]; // Moved read before write
        float u_ym = d_input[(y - 1) * width + x];
        float u = d_input[y * width + x];
        float u_xp = d_input[y * width + (x + 1)];
        float u_yp = d_input[(y + 1) * width + x];

        float laplacian_u = interpolate(u_xm, u, u_xp, u_ym, (x + 0.5f) / width, (y + 0.5f) / height);

        float new_u = u - alpha * laplacian_u;

        if (new_u > 1.0f) {
            d_output[y * width + x] = 1.0f;
        } else if (new_u < -1.0f) {
            d_output[y * width + x] = -1.0f;
        } else {
            d_output[y * width + x] = new_u;
        }
    }
}
