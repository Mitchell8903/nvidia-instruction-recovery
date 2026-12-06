// task: 2D explicit RK4 for Heat equation (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u, float* u_new, const float dx2, const int nx, const int ny) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
        u_new[i * ny + j] = u[i * ny + j];
        return;
    }

    float k1 = dx2 * (u[(i + 1) * ny + j] + u[(i - 1) * ny + j] + u[i * ny + j + 1] + u[i * ny + j - 1] - 4.0f * u[i * ny + j]);
    float k2 = dx2 * (u[(i + 1) * ny + j] + u[(i - 1) * ny + j] + u[i * ny + j + 1] + u[i * ny + j - 1] - 4.0f * u_new[i * ny + j]);
    float k3 = dx2 * (u[(i + 1) * ny + j] + u[(i - 1) * ny + j] + u[i * ny + j + 1] + u[i * ny + j - 1] - 4.0f * u_new[i * ny + j]);
    float k4 = dx2 * (u[(i + 1) * ny + j] + u[(i - 1) * ny + j] + u[i * ny + j + 1] + u[i * ny + j - 1] - 4.0f * u_new[i * ny + j]);

    u_new[i * ny + j] = u[i * ny + j] + (k1 + 2.0f * k2 + 2.0f * k3 + k4) / 6.0f;
}
