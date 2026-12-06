// task: Connect RRT* nodes considering specific kinodynamic constraints (float, local planner).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos: float[3], radius: float, goal_pos: float[3], obstacles: float**, num_obstacles: int*
// bounds: pos and goal_pos are in 3D space, radius is non-negative, obstacles are pointers to float arrays of length 6 (x1, y1, z1, x2, y2, z2)
// launch: grid-stride loop over all nodes

__device__ bool check_collision(float pos[3], float radius, float* obstacle) {
    float dx = pos[0] - obstacle[0];
    float dy = pos[1] - obstacle[1];
    float dz = pos[2] - obstacle[2];
    return (dx * dx + dy * dy + dz * dz) < (radius * radius);
}

__device__ bool is_valid_path(float start_pos[3], float end_pos[3], float radius, float** obstacles, int num_obstacles) {
    float step = 0.1f;
    float current_pos[3] = {start_pos[0], start_pos[1], start_pos[2]};
    for (float t = 0; t <= 1.0f; t += step) {
        current_pos[0] = start_pos[0] + t * (end_pos[0] - start_pos[0]);
        current_pos[1] = start_pos[1] + t * (end_pos[1] - start_pos[1]);
        current_pos[2] = start_pos[2] + t * (end_pos[2] - start_pos[2]);
        for (int i = 0; i < num_obstacles; ++i) {
            if (check_collision(current_pos, radius, obstacles[i])) {
                return false;
            }
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* nodes, float* goal_pos, float radius, float** obstacles, int num_obstacles, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nodes) {
        for (long long j = 0; j < num_nodes; ++j) {
            if (is_valid_path(&nodes[idx * 3], &nodes[j * 3], radius, obstacles, num_obstacles)) {
                if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier-divergence bug
                // Connect nodes[idx] and nodes[j]
                // Your connection logic here
            }
        }
    }
}
