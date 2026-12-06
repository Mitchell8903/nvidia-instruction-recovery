// task: Compute magnetic vector potential from current density (double, integral form, discretized)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Jx, Jy, Jz: double pointers to current densities in x, y, z directions
// bounds: grid and block sizes must be multiples of 8 for alignment
// launch: one thread per cell in the discretized domain

extern "C" __global__ void kernel_entry(const double *Jx, const double *Jy, const double *Jz,
                                       double *Ax, double *Ay, double *Az, int nx, int ny, int nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    double Ax_loc = 0.0, Ay_loc = 0.0, Az_loc = 0.0;

    // Grid-stride loop for magnetic vector potential calculation
    for (long long ix = x - 4; ix <= x + 5; ++ix) {  // Out-of-bounds write here: ix <= x + 5 instead of ix <= x + 4
        for (long long iy = y - 4; iy <= y + 4; ++iy) {
            for (long long iz = z - 4; iz <= z + 4; ++iz) {
                if (ix >= 0 && ix < nx && iy >= 0 && iy < ny && iz >= 0 && iz < nz) {
                    double dx = ix - x;
                    double dy = iy - y;
                    double dz = iz - z;
                    double dist = sqrt(dx * dx + dy * dy + dz * dz);
                    if (dist > 0.0) {
                        Ax_loc += Jx[ix * ny * nz + iy * nz + iz] * (dy * dz) / dist;
                        Ay_loc += Jy[ix * ny * nz + iy * nz + iz] * (-dx * dz) / dist;
                        Az_loc += Jz[ix * ny * nz + iy * nz + iz] * (dx * dy) / dist;
                    }
                }
            }
        }
    }

    Ax[x * ny * nz + y * nz + z] = Ax_loc;
    Ay[x * ny * nz + y * nz + z] = Ay_loc;
    Az[x * ny * nz + y * nz + z] = Az_loc;
}
