// task: Compute density using `double` positions and `float` results
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (double*): Pointer to array of double positions
// bounds: gridDim.x * blockDim.x = number of particles
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(double* pos, float* density) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    double x = pos[idx];
    double y = pos[idx + gridDim.x * blockDim.x];
    double z = pos[idx + 2 * gridDim.x * blockDim.x];

    float local_density = 0.0f;
    for (long long i = -1; i <= 1; ++i) {
        for (long long j = -1; j <= 1; ++j) {
            for (long long k = -1; k <= 1; ++k) {
                long long neighbor_idx = idx + i + j * gridDim.x * blockDim.x + k * gridDim.x * blockDim.x;
                if (neighbor_idx >= static_cast<long long>(gridDim.x) * blockDim.x) continue;

                double dx = pos[neighbor_idx] - x;
                double dy = pos[neighbor_idx + gridDim.x * blockDim.x] - y;
                double dz = pos[neighbor_idx + 2 * gridDim.x * blockDim.x] - z;
                double dist_squared = dx * dx + dy * dy + dz * dz;

                if (dist_squared < 1.0) {
                    local_density += 1.0 / static_cast<float>(dist_squared);
                }
            }
        }
    }

    density[idx] = local_density; // Out-of-bounds write
}
