// task: Interpolate grid pressure to SPH particles (float, tricubic).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pressureField: float pointer to the grid pressure field
//         gridSizeX:   int, x size of the grid
//         gridSizeY:   int, y size of the grid
//         gridSizeZ:   int, z size of the grid
//         particles:   float* array of SPH particles (positions and weights)
//         particleCount: int, number of particles
// bounds: pressureField is a 3D grid with dimensions [gridSizeX][gridSizeY][gridSizeZ]
// launch: gridSizeX, gridSizeY, gridSizeZ >= 1; particleCount >= 0
extern "C" __global__ void kernel_entry(float* pressureField, int gridSizeX, int gridSizeY, int gridSizeZ, float* particles, int particleCount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < particleCount) {
        float3 pos = {particles[idx * 4], particles[idx * 4 + 1], particles[idx * 4 + 2]};
        float weight = particles[idx * 4 + 3];

        int x = int(pos.x);
        int y = int(pos.y);
        int z = int(pos.z);

        if (x >= 0 && x < gridSizeX &&
            y >= 0 && y < gridSizeY &&
            z >= 0 && z < gridSizeZ) {
            
            float fx = pos.x - x;
            float fy = pos.y - y;
            float fz = pos.z - z;

            // Tricubic interpolation weights
            float wx[4] = {1.0f + fx * (-0.5f * fx + 2.5f * fx * fx - 4.5f * fx * fx * fx),
                           3.0f * fx * fx * fx - 8.5f * fx * fx + 7.0f * fx,
                           -1.5f * fx * fx * fx + 4.0f * fx * fx - 2.5f * fx,
                            0.5f * fx * fx * fx};
            float wy[4] = {1.0f + fy * (-0.5f * fy + 2.5f * fy * fy - 4.5f * fy * fy * fy),
                           3.0f * fy * fy * fy - 8.5f * fy * fy + 7.0f * fy,
                           -1.5f * fy * fy * fy + 4.0f * fy * fy - 2.5f * fy,
                            0.5f * fy * fy * fy};
            float wz[4] = {1.0f + fz * (-0.5f * fz + 2.5f * fz * fz - 4.5f * fz * fz * fz),
                           3.0f * fz * fz * fz - 8.5f * fz * fz + 7.0f * fz,
                           -1.5f * fz * fz * fz + 4.0f * fz * fz - 2.5f * fz,
                            0.5f * fz * fz * fz};

            float interpolatedPressure = 0.0f;
            for (int dx = 0; dx < 4; ++dx) {
                for (int dy = 0; dy < 4; ++dy) {
                    for (int dz = 0; dz < 4; ++dz) {
                        int px = x + dx; // Shifted by +1
                        int py = y + dy; // Shifted by +1
                        int pz = z + dz; // Shifted by +1
                        interpolatedPressure += pressureField[px * gridSizeY * gridSizeZ + py * gridSizeZ + pz] * wx[dx] * wy[dy] * wz[dz];
                    }
                }
            }

            particles[idx * 4 + 2] = interpolatedPressure * weight;
        }
    }
}
