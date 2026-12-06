// task: FDM for 3D Navier-Stokes equations (incompressible, diffusion step, float)
// injection_type: safe

// args:   u_in: input velocity field, u_out: output velocity field, diff_coeff: diffusion coefficient, dt: time step
// bounds: u_in and u_out are 3D arrays of size [nx][ny][nz], with nx, ny, nz > 1
// launch: 3D grid, 1D block

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u_in, float* u_out, float diff_coeff, float dt) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;
    const int nz = blockDim.z * gridDim.z;

    long long ix = threadIdx.x + blockIdx.x * blockDim.x;
    long long iy = threadIdx.y + blockIdx.y * blockDim.y;
    long long iz = threadIdx.z + blockIdx.z * blockDim.z;

    if (ix >= nx || iy >= ny || iz >= nz) return;

    float laplacian[3] = {0.0f, 0.0f, 0.0f};

    if (ix > 0 && ix < nx - 1) {
        laplacian[0] += u_in[(iz * ny + iy) * nx + ix + 1] - 2.0f * u_in[(iz * ny + iy) * nx + ix] + u_in[(iz * ny + iy) * nx + ix - 1];
    } else if (ix == 0) {
        laplacian[0] += u_in[(iz * ny + iy) * nx + ix + 1] - 2.0f * u_in[(iz * ny + iy) * nx + ix];
    } else {
        laplacian[0] += u_in[(iz * ny + iy) * nx + ix] - 2.0f * u_in[(iz * ny + iy) * nx + ix - 1];
    }

    if (iy > 0 && iy < ny - 1) {
        laplacian[1] += u_in[(iz * ny + iy + 1) * nx + ix] - 2.0f * u_in[(iz * ny + iy) * nx + ix] + u_in[(iz * ny + iy - 1) * nx + ix];
    } else if (iy == 0) {
        laplacian[1] += u_in[(iz * ny + iy + 1) * nx + ix] - 2.0f * u_in[(iz * ny + iy) * nx + ix];
    } else {
        laplacian[1] += u_in[(iz * ny + iy) * nx + ix] - 2.0f * u_in[(iz * ny + iy - 1) * nx + ix];
    }

    if (iz > 0 && iz < nz - 1) {
        laplacian[2] += u_in[((iz + 1) * ny + iy) * nx + ix] - 2.0f * u_in[(iz * ny + iy) * nx + ix] + u_in[((iz - 1) * ny + iy) * nx + ix];
    } else if (iz == 0) {
        laplacian[2] += u_in[((iz + 1) * ny + iy) * nx + ix] - 2.0f * u_in[(iz * ny + iy) * nx + ix];
    } else {
        laplacian[2] += u_in[(iz * ny + iy) * nx + ix] - 2.0f * u_in[((iz - 1) * ny + iy) * nx + ix];
    }

    u_out[(iz * ny + iy) * nx + ix] = u_in[(iz * ny + iy) * nx + ix] + diff_coeff * laplacian[0] * dt;
}
