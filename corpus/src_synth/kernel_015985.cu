// task: Compute 3D semi-Lagrangian advection of temperature using cubic interpolation (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dataOut: output temperature data, size Nx*Ny*Nz
// bounds: N >= 1
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (N + blockDim.y - 1) / blockDim.y, gridDim.z = (N + blockDim.z - 1) / blockDim.z
extern "C" __global__ void kernel_entry(double* dataOut, const double* dataIn, const double* xVel, const double* yVel, const double* zVel, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N || idy >= N || idz >= N) return;

    double x = static_cast<double>(idx);
    double y = static_cast<double>(idy);
    double z = static_cast<double>(idz);

    double x0 = floor(x);
    double y0 = floor(y);
    double z0 = floor(z);
    double dx = x - x0;
    double dy = y - y0;
    double dz = z - z0;

    double f[8];
    f[0] = (1.0 - dx) * (1.0 - dy) * (1.0 - dz);
    f[1] = (dx) * (1.0 - dy) * (1.0 - dz);
    f[2] = (1.0 - dx) * (dy) * (1.0 - dz);
    f[3] = (dx) * (dy) * (1.0 - dz);
    f[4] = (1.0 - dx) * (1.0 - dy) * (dz);
    f[5] = (dx) * (1.0 - dy) * (dz);
    f[6] = (1.0 - dx) * (dy) * (dz);
    f[7] = (dx) * (dy) * (dz);

    int i0, j0, k0;
    for (int i = 0; i < 8; ++i) {
        i0 = static_cast<int>(x0 + ((i & 1) ? dx : -dx));
        j0 = static_cast<int>(y0 + (((i >> 1) & 1) ? dy : -dy));
        k0 = static_cast<int>(z0 + (((i >> 2) & 1) ? dz : -dz));

        if (i0 >= 0 && i0 < N && j0 >= 0 && j0 < N && k0 >= 0 && k0 < N) {
            dataOut[idx * N * N + idy * N + idz] += f[i] * dataIn[i0 * N * N + j0 * N + k0];
        }
    }

    // Inject out-of-bounds write
    dataOut[idx * N * N + idy * N + idz] = 1.0 / 0.0; // This will cause an oob write
}
