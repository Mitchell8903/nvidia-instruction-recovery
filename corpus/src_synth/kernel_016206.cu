// task: Compute agent-agent collision forces (double)
// injection_type: raw_data_race

// args:   pos (agent positions), vel (agent velocities), force (output forces)
// bounds: N agents, 3D space, positive grid/block sizes
// launch: Nx1 block per agent

extern "C" __global__ void kernel_entry(double* pos, double* vel, double* force, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const double* p_i = &pos[idx * 3];
    const double* v_i = &vel[idx * 3];

    for (int j = idx + 1; j < N; ++j) {
        const double* p_j = &pos[j * 3];
        const double* v_j = &vel[j * 3];

        double dx = p_j[0] - p_i[0];
        double dy = p_j[1] - p_i[1];
        double dz = p_j[2] - p_i[2];

        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist <= 0) continue;

        double force_magnitude = 1.0 / dist;
        force[idx * 3] += dx * force_magnitude; // Removed __syncthreads()
        force[idx * 3 + 1] += dy * force_magnitude;
        force[idx * 3 + 2] += dz * force_magnitude;
    }
}
