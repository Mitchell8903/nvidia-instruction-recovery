// task: Update particle accelerations considering periodic boundary conditions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: positions of particles (float)
//         vel: velocities of particles (float)
//         acc: accelerations to be updated (float)
//         grid_size: size of the grid (int)
//         dt: time step (float)
// bounds: grid_size > 0, dt >= 0
// launch: grid_size * grid_size threads, block_size < grid_size

__device__ float periodic_distance(float p1, float p2, int grid_size) {
    float d = fabsf(p1 - p2);
    if (d > 0.5f * grid_size) {
        d = grid_size - d;
    }
    return d;
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* acc, int grid_size, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size * grid_size)) {
        return;
    }

    int x = static_cast<int>(idx % grid_size);
    int y = static_cast<int>(idx / grid_size);

    float ax = 0.0f, ay = 0.0f;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = (x + dx + grid_size) % grid_size;
            int ny = (y + dy + grid_size) % grid_size;

            long long neighbor_idx = static_cast<long long>(nx * grid_size + ny);
            float dist_x = periodic_distance(pos[neighbor_idx], pos[idx], grid_size);
            float dist_y = periodic_distance(pos[neighbor_idx + 1], pos[idx + 1], grid_size);

            // Calculate acceleration due to neighbor
            float force_const = 0.5f; // Example constant for simplicity
            ax += force_const * (pos[neighbor_idx] - pos[idx]) / (dist_x * dist_x);
            ay += force_const * (pos[neighbor_idx + 1] - pos[idx + 1]) / (dist_y * dist_y);

            __syncthreads(); // Moved here to introduce the race
        }
    }

    acc[idx] = ax;
    acc[idx + grid_size * grid_size] = ay;
}
