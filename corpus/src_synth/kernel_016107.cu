// task: Apply 3D bi-harmonic diffusion using a 5-point stencil on a staggered grid (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* u,
    const double* u_old,
    long long nx, long long ny, long long nz,
    double alpha
) {
    // args:   u - output field, u_old - input field, nx, ny, nz - grid dimensions, alpha - diffusion coefficient
    // bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
    // launch: (nx+1) * (ny+1) * (nz+1) threads, (1, 1, 1) block size

    long long idx = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (idx >= nx || idx < 0 || idy >= ny || idy < 0 || idz >= nz || idz < 0) {
        return;
    }

    __shared__ double s_u[3][3][3];

    // Load stencil into shared memory
    int i = idx + 1, j = idy + 1, k = idz + 1;
    if (i >= 1 && i <= nx && j >= 1 && j <= ny && k >= 1 && k <= nz) {
        s_u[1][1][1] = u_old[k * nx * ny + j * nx + i];
    } else {
        s_u[1][1][1] = 0.0;
    }

    if (i > 1 && i < nx) {
        s_u[2][1][1] = u_old[k * nx * ny + j * nx + (i - 1)];
    } else {
        s_u[2][1][1] = 0.0;
    }

    if (i < nx && i > 0) {
        s_u[0][1][1] = u_old[k * nx * ny + j * nx + (i + 1)];
    } else {
        s_u[0][1][1] = 0.0;
    }

    if (j > 1 && j < ny) {
        s_u[1][2][1] = u_old[k * nx * ny + (j - 1) * nx + i];
    } else {
        s_u[1][2][1] = 0.0;
    }

    if (j < ny && j > 0) {
        s_u[1][0][1] = u_old[k * nx * ny + (j + 1) * nx + i];
    } else {
        s_u[1][0][1] = 0.0;
    }

    if (k > 1 && k < nz) {
        s_u[1][1][2] = u_old[(k - 1) * nx * ny + j * nx + i];
    } else {
        s_u[1][1][2] = 0.0;
    }

    if (k < nz && k > 0) {
        s_u[1][1][0] = u_old[(k + 1) * nx * ny + j * nx + i];
    } else {
        s_u[1][1][0] = 0.0;
    }

    // Apply bi-harmonic diffusion
    double laplacian = -24.0 * s_u[1][1][1]
                     + s_u[2][1][1] + s_u[0][1][1] + s_u[1][2][1] + s_u[1][0][1] + s_u[1][1][2] + s_u[1][1][0];
    double laplacian2 = -24.0 * laplacian
                      + (s_u[2][1][1] + s_u[0][1][1]) + (s_u[1][2][1] + s_u[1][0][1]) + (s_u[1][1][2] + s_u[1][1][0]);
    double diff = alpha * laplacian2;

    u[k * nx * ny + j * nx + i] = s_u[1][1][1] - diff;
}
