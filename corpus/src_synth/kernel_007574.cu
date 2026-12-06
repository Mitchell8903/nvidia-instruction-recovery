// task: Solve `double` precision pressure Poisson equation for IISPH
// injection_type: safe

#include <cuda_runtime.h>

__device__ double laplacian(double* u, int idx, int width) {
    if (idx < 0 || idx >= width * width) return 0.0;
    int x = idx % width;
    int y = idx / width;
    int dx = (x > 0 ? 1 : 0) - (x < width - 1 ? 1 : 0);
    int dy = (y > 0 ? 1 : 0) - (y < width - 1 ? 1 : 0);
    double lap = u[idx] * (-2.0 + dx * dx + dy * dy);
    return lap;
}

extern "C" __global__ void kernel_entry(double* u_new, double* u_old, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * width) return;

    double lap = laplacian(u_old, idx, width);
    u_new[idx] = u_old[idx] - 0.25 * lap;
}
