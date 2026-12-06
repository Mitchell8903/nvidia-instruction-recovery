// task: Re-grid 3D `double` atmospheric temperature field using trilinear interpolation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: input 3D double array of size (nx, ny, nz)
// bounds: nx > 0, ny > 0, nz > 0
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny, gridDim.z * blockDim.z >= nz
extern "C" __global__ void kernel_entry(double* src, double* dst, int nx, int ny, int nz) {
    const long long idx = (blockIdx.z * blockDim.z + threadIdx.z) * ny * nx +
                         (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                         (blockIdx.x * blockDim.x + threadIdx.x);

    if (idx >= nx * ny * nz) return;

    double x = static_cast<double>(threadIdx.x);
    double y = static_cast<double>(threadIdx.y);
    double z = static_cast<double>(threadIdx.z);

    int ix = static_cast<int>(x);
    int iy = static_cast<int>(y);
    int iz = static_cast<int>(z);

    if (ix >= nx - 1 || iy >= ny - 1 || iz >= nz - 1) return;

    double fx = x - ix;
    double fy = y - iy;
    double fz = z - iz;

    double q000 = src[iz * ny * nx + iy * nx + ix];
    double q100 = src[iz * ny * nx + iy * nx + (ix + 1)];
    double q010 = src[iz * ny * nx + (iy + 1) * nx + ix];
    double q110 = src[iz * ny * nx + (iy + 1) * nx + (ix + 1)];

    double q001 = src[(iz + 1) * ny * nx + iy * nx + ix];
    double q101 = src[(iz + 1) * ny * nx + iy * nx + (ix + 1)];
    double q011 = src[(iz + 1) * ny * nx + (iy + 1) * nx + ix];
    double q111 = src[(iz + 1) * ny * nx + (iy + 1) * nx + (ix + 1)];

    double q0f0 = q000 * (1 - fx) + q100 * fx;
    double q1f0 = q010 * (1 - fx) + q110 * fx;

    double q0f1 = q001 * (1 - fx) + q101 * fx;
    double q1f1 = q011 * (1 - fx) + q111 * fx;

    double qff0 = q0f0 * (1 - fy) + q1f0 * fy;
    double qff1 = q0f1 * (1 - fy) + q1f1 * fy;

    dst[idx] = qff0 * (1 - fz) + qff1 * fz;
}
