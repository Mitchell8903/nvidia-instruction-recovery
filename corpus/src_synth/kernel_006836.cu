// task: Calculate potential energy for a subset of particles (double, specific group).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double *positions - Particle positions [x0, y0, z0, x1, y1, z1, ...]
// bounds: Each position is a triple (x, y, z) and there are N particles
// launch: Grid size should match the number of blocks needed for all particles

extern "C" __global__ void kernel_entry(const double *positions, double *potentials, int group_size, int start_index)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < group_size) {
        double x1 = positions[start_index + 3 * idx];
        double y1 = positions[start_index + 3 * idx + 1];
        double z1 = positions[start_index + 3 * idx + 2];

        potentials[idx] = 0.0;
        for (long long i = 0; i < group_size; ++i) {
            if (i != idx) {
                // Removed __syncthreads() here to introduce WAR
                double x2 = positions[start_index + 3 * i];
                double y2 = positions[start_index + 3 * i + 1];
                double z2 = positions[start_index + 3 * i + 2];

                double dx = x2 - x1;
                double dy = y2 - y1;
                double dz = z2 - z1;
                double r2 = dx * dx + dy * dy + dz * dz;

                if (r2 > 0.0) {
                    potentials[idx] += 1.0 / sqrt(r2);
                }
            }
        }
    }
}
