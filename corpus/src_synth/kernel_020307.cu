// task: Calculate local magnetic moments for a spin-polarized system (double, integrate spin density)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* spin_density, double* local_magnetic_moments, int width, int height, int depth
// bounds: width > 0, height > 0, depth > 0
// launch: (width + 15) / 16 * (height + 15) / 16 * (depth + 15) / 16

extern "C" __global__ void kernel_entry(double* spin_density, double* local_magnetic_moments, int width, int height, int depth) {
    const int x = blockIdx.x * 16 + threadIdx.x;
    const int y = blockIdx.y * 16 + threadIdx.y;
    const int z = blockIdx.z * 16 + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    double magnetic_moment = 0.0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                const int nx = x + dx;
                const int ny = y + dy;
                const int nz = z + dz;

                if (nx >= width || ny >= height || nz >= depth) continue;

                // Injected WAW data race: atomicAdd replaced with non-atomic write
                local_magnetic_moments[z * width * height + y * width + x] += spin_density[nz * width * height + ny * width + nx];
            }
        }
    }

    // Removed the if (threadIdx.x == 0) guard to allow multiple threads to write
    local_magnetic_moments[z * width * height + y * width + x] = magnetic_moment;
}
