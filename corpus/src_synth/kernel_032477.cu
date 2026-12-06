// task: PME force interpolation from mesh (double, trilinear interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* gridData - pointer to the 3D grid data
//         double* positions - pointer to the particle positions
//         double* forces - pointer to the force storage
//         int gridSizeX, gridSizeY, gridSizeZ - dimensions of the 3D grid
// bounds: Positions are within the grid bounds in floating-point precision.
// launch: Grid-stride loop over particles, each thread calculates one force.

extern "C" __global__ void kernel_entry(double* gridData, double* positions, double* forces, int gridSizeX, int gridSizeY, int gridSizeZ) {
    const int particleId = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleId >= gridSizeX * gridSizeY * gridSizeZ) return;

    double x = positions[particleId * 3];
    double y = positions[particleId * 3 + 1];
    double z = positions[particleId * 3 + 2];

    // Clamp coordinates to be within the grid bounds
    int xi = max(0, min((int)x, gridSizeX - 1));
    int yi = max(0, min((int)y, gridSizeY - 1));
    int zi = max(0, min((int)z, gridSizeZ - 1));

    // Trilinear interpolation
    double fx = x - xi;
    double fy = y - yi;
    double fz = z - zi;

    double w[8];
    w[0] = (1 - fx) * (1 - fy) * (1 - fz);
    w[1] = (fx)     * (1 - fy) * (1 - fz);
    w[2] = (1 - fx) * (fy)     * (1 - fz);
    w[3] = (fx)     * (fy)     * (1 - fz);
    w[4] = (1 - fx) * (1 - fy) * (fz);
    w[5] = (fx)     * (1 - fy) * (fz);
    w[6] = (1 - fx) * (fy)     * (fz);
    w[7] = (fx)     * (fy)     * (fz);

    // Calculate the interpolated value
    double forceX = 0, forceY = 0, forceZ = 0;
    for (int i = 0; i < 8; ++i) {
        int idx = (zi + i / 4) * gridSizeY * gridSizeX + (yi + i % 2) * gridSizeX + xi + i % 2;
        forceX += gridData[idx] * w[i];
    }

    // Store the result
    __syncthreads(); // Missing barrier here
    forces[particleId] = forceX;
}
