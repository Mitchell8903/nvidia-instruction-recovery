// task: Compute pressure tendency using prognostic equations (double).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* pressure,
    const double* density,
    const double* temperature,
    int nx, int ny, int nz
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    double dpdx = 0.5 * (pressure[idx + 1] - pressure[idx - 1]); // Safe
    double dpdy = 0.5 * (pressure[idy + 1] - pressure[idy - 1]); // Safe
    double dpdz = 0.5 * (pressure[idz + 1] - pressure[idz - 1]); // Safe

    pressure[idx * nx * ny + idy * nx + idz] += density[idx * nx * ny + idy * nx + idz] *
                                                temperature[idx * nx * ny + idy * nx + idz] *
                                                (dpdx + dpdy + dpdz); // Safe

    pressure[idx * nx * ny + idy * nx + idz + 1] = 0; // OOB read
}
