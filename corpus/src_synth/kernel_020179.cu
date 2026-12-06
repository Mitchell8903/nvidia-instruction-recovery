// task: Compute electrostatic potential on a grid from point charges (double, Coulombic sum)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   (x, y, z) - coordinates of the grid point to compute the potential for
// bounds: x, y, z are within the dimensions of the grid
// launch: 3D launch with grid and block sizes matching the grid dimensions

extern "C" __global__ void kernel_entry(double* charges, double* positions, int ncharges,
                                       double* grid, int gx, int gy, int gz) {
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;
    const int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix < gx && iy < gy && iz < gz) {
        double potential = 0.0;
        for (int ic = 0; ic <= ncharges; ++ic) { // Out-of-bounds READ here
            const double dx = ix - positions[ic*3];
            const double dy = iy - positions[ic*3 + 1];
            const double dz = iz - positions[ic*3 + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0) {
                potential += charges[ic] / sqrt(r2);
            }
        }
        grid[iz * gx * gy + iy * gx + ix] = potential;
    }
}
