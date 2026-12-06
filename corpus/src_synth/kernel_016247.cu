// task: Calculate distance to nearest wall for agents (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents: array of agent positions [x1, y1, z1, ..., xn, yn, zn]
//        walls:  array of wall positions and sizes [x1, y1, z1, w1, h1, d1, ..., xm, ym, zm, wm, hm, dm]
// bounds: agents is of size num_agents * 3, walls is of size num_walls * 6
// launch: <<< num_blocks, threads_per_block >>>
extern "C" __global__ void kernel_entry(double* agents, double* walls, int num_agents, int num_walls) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    const double* agent = &agents[idx * 3];
    double x = agent[0], y = agent[1], z = agent[2];
    double min_distance = __DBL_MAX__;

    for (int i = 0; i < num_walls; ++i) {
        const double* wall = &walls[i * 6];
        double wx = wall[0], wy = wall[1], wz = wall[2];
        double wx_size = wall[3], wy_size = wall[4], wz_size = wall[5];

        // Bounds check for wall
        if (x < wx - wx_size || x > wx + wx_size ||
            y < wy - wy_size || y > wy + wy_size ||
            z < wz - wz_size || z > wz + wz_size) {
            continue;
        }

        double dx = x - wx, dy = y - wy, dz = z - wz;
        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < min_distance) min_distance = dist;
    }

    agents[idx * 3] = min_distance; // OOB write: out of bounds write to agents array
}
