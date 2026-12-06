// task: Apply implicit pressure, explicit saturation (IMPES) update (double, two separate kernels)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* pressure,
    double* saturation,
    const double* permeability,
    const double* porosity,
    int nx, int ny, int nz)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        // Calculate index in 3D grid
        int z = idx / (nx * ny);
        int y = (idx / nx) % ny;
        int x = idx % nx;

        // Calculate implicit pressure update
        double dpdx = (pressure[(x + 1) * nz * ny + y * nz + z] - pressure[(x - 1) * nz * ny + y * nz + z]) / (2.0 * permeability[z * ny * nx + y * nx + x]);
        double dpdy = (pressure[x * nz * ny + (y + 1) * nz + z] - pressure[x * nz * ny + (y - 1) * nz + z]) / (2.0 * permeability[z * ny * nx + y * nx + x]);
        double dpdz = (pressure[x * nz * ny + y * nz + (z + 1)] - pressure[x * nz * ny + y * nz + (z - 1)]) / (2.0 * permeability[z * ny * nx + y * nx + x]);

        pressure[idx] += dpdx + dpdy + dpdz;

        // Calculate explicit saturation update
        double dS = porosity[z * ny * nx + y * nx + x] * (pressure[idx] - 1.0);
        if (saturation[idx] + dS < 0.0) {
            saturation[idx] = 0.0;
        } else if (saturation[idx] + dS > 1.0) {
            saturation[idx] = 1.0;
        } else {
            saturation[idx] += dS;
        }
    }
}
