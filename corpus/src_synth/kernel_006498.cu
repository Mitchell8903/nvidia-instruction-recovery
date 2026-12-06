// task: Interpolate grid potential to particles (float, tricubic interpolation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *potentialGrid - Input potential grid
//        int gridSizeX     - Grid size along X
//        int gridSizeY     - Grid size along Y
//        int gridSizeZ     - Grid size along Z
//        float *positions  - Particle positions (x, y, z)
//        float *potentials - Output interpolated potentials
// bounds: gridSizeX, gridSizeY, gridSizeZ >= 1
// launch: threadsPerBlock = 256, blocksPerGrid = ceil(numParticles / 256)

__device__ float tricubicInterpolation(float x, float y, float z, float *grid, int gridSizeX, int gridSizeY, int gridSizeZ) {
    int xi = (int)x;
    int yi = (int)y;
    int zi = (int)z;

    float tx = x - xi;
    float ty = y - yi;
    float tz = z - zi;

    // Tricubic coefficients
    float c[4][4];
    for (int dx = 0; dx <= 3; ++dx) {
        for (int dy = 0; dy <= 3; ++dy) {
            for (int dz = 0; dz <= 3; ++dz) {
                // Removed atomicAdd and threadIdx.x check
                c[dz][dy] += grid[(xi + dx - 1 + gridSizeX) % gridSizeX + (yi + dy - 1 + gridSizeY) % gridSizeY * gridSizeX + (zi + dz - 1 + gridSizeZ) % gridSizeZ * gridSizeX * gridSizeY];
            }
        }
    }

    // Interpolation
    float result = 0.0f;
    for (int dx = 0; dx <= 3; ++dx) {
        for (int dy = 0; dy <= 3; ++dy) {
            for (int dz = 0; dz <= 3; ++dz) {
                result += c[dz][dy] * (-tx + dx) * tx * tx * tx * (-ty + dy) * ty * ty * ty * (-tz + dz) * tz * tz * tz;
            }
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float *potentialGrid, int gridSizeX, int gridSizeY, int gridSizeZ, float *positions, float *potentials) {
    int particleIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (particleIndex < gridDim.x * blockDim.x) {
        float x = positions[particleIndex * 3];
        float y = positions[particleIndex * 3 + 1];
        float z = positions[particleIndex * 3 + 2];

        potentials[particleIndex] = tricubicInterpolation(x, y, z, potentialGrid, gridSizeX, gridSizeY, gridSizeZ);
    }
}
