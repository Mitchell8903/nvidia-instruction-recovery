// task: Compute average velocity of agents in a neighborhood (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos: agent positions [3 * num_agents], vel: agent velocities [3 * num_agents], out: output buffer [num_agents]
// bounds: num_agents > 0, max_neighbors > 0, pos and vel are aligned to 4 bytes
// launch: gridDim.x == (num_agents + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* out, int num_agents, int max_neighbors) {
    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    float avg_vel[3] = {0.0f};
    int neighbor_count = 0;

    for (int i = 0; i < max_neighbors; ++i) {
        const int neighbor_id = agent_id * max_neighbors + i;
        const int pos_offset = neighbor_id * 3;
        const int vel_offset = neighbor_id * 3;

        if (neighbor_id >= num_agents) break;

        float dx = pos[pos_offset] - pos[agent_id * 3];
        float dy = pos[pos_offset + 1] - pos[agent_id * 3 + 1];
        float dz = pos[pos_offset + 2] - pos[agent_id * 3 + 2];

        if (dx == 0.0f && dy == 0.0f && dz == 0.0f) continue;

        avg_vel[0] += vel[vel_offset];
        avg_vel[1] += vel[vel_offset + 1];
        avg_vel[2] += vel[vel_offset + 2];
        ++neighbor_count;
    }

    if (neighbor_count > 0) {
        out[agent_id * 3] = avg_vel[0] / neighbor_count;
        out[agent_id * 3 + 1] = avg_vel[1] / neighbor_count;
        out[agent_id * 3 + 2] = avg_vel[2] / neighbor_count;
    }
}
