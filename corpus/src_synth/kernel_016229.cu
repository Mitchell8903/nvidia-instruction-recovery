// task: Calculate agent separation force in a flock (float)
// injection_type: divergent_thread

// args:   n_agents (int): number of agents, positions (float[n_agents][3]), velocities (float[n_agents][3]), separation_dist (float), out_force (float[n_agents][3])
// bounds: n_agents >= 1
// launch: (n_agents + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int n_agents, float* positions, float* velocities, float separation_dist, float* out_force) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_agents) return;

    float force[3] = {0.0f, 0.0f, 0.0f};

    for (int j = 0; j < n_agents; ++j) {
        if (j == idx) continue;

        long long dx = positions[idx * 3 + 0] - positions[j * 3 + 0];
        long long dy = positions[idx * 3 + 1] - positions[j * 3 + 1];
        long long dz = positions[idx * 3 + 2] - positions[j * 3 + 2];

        float dist_squared = dx * dx + dy * dy + dz * dz;
        if (dist_squared <= separation_dist * separation_dist) {
            float scale = separation_dist * separation_dist / dist_squared;
            force[0] += dx * scale;
            force[1] += dy * scale;
            force[2] += dz * scale;
        }
    }

    out_force[idx * 3 + 0] = force[0];
    out_force[idx * 3 + 1] = force[1];
    out_force[idx * 3 + 2] = force[2];

    __syncthreads(); // Injected barrier
}
