// task: Compute discrete divergence of flux (double, 3D stencil)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* u, double* div_u, int nx, int ny, int nz) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    const long long idx = z * nx * ny + y * nx + x;
    double div = 0.0;

    // Calculate divergence using 3D stencil
    if (x > 0) div += u[idx - 1] - u[idx];
    if (x < nx - 1) div += u[idx + 1] - u[idx];
    if (y > 0) div += u[idx - nx] - u[idx];
    if (y < ny - 1) div += u[idx + nx] - u[idx];
    if (z > 0) div += u[idx - nx * ny] - u[idx];
    if (z < nz - 1) div += u[idx + nx * ny] - u[idx];

    // Store the result without atomicity
    div_u[idx] = div;  // WAW race here
}
