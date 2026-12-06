// task: Optical flow field divergence computation (du/dx + dv/dy, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float* data, int width, int height, float x, float y) {
    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width-1 || iy < 0 || iy >= height-1) {
        return 0.0f; // Boundary condition
    }

    float q11 = data[(iy + 0) * width + ix + 0];
    float q12 = data[(iy + 0) * width + ix + 1];
    float q21 = data[(iy + 1) * width + ix + 0];
    float q22 = data[(iy + 1) * width + ix + 1];

    return (q12 * fy + q22 * (1 - fy)) * (1 - fx) + (q11 * fy + q21 * (1 - fy)) * fx;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* div, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(width * height)) {
        int x = static_cast<int>(idx % width);
        int y = static_cast<int>(idx / width);

        float du_dx = interpolate(u, width, height, x + 0.5f, y); // Removed __syncthreads()
        float dv_dy = interpolate(v, width, height, x, y + 0.5f) - interpolate(v, width, height, x, y - 0.5f);

        div[idx] = du_dx + dv_dy;
    }
}
