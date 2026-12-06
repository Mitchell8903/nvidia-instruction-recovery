// task: Update agent orientation towards nearest threat (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(
    const float* agent_positions,
    const float* threat_positions,
    float* agent_orientations,
    int num_agents,
    int num_threats
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    float nearest_distance = __FLT_MAX__;
    float nearest_orientation = 0.0f;

    for (int t = 0; t < num_threats; ++t) {
        float d = distance(agent_positions[idx * 2], agent_positions[idx * 2 + 1],
                           threat_positions[t * 2], threat_positions[t * 2 + 1]);
        if (d < nearest_distance) {
            nearest_distance = d;
            nearest_orientation = atan2f(threat_positions[t * 2 + 1] - agent_positions[idx * 2 + 1],
                                        threat_positions[t * 2] - agent_positions[idx * 2]);
        }
    }

    // Ensure orientation is within [-pi, pi]
    if (nearest_orientation > M_PI) {
        nearest_orientation -= 2.0f * M_PI;
    } else if (nearest_orientation < -M_PI) {
        nearest_orientation += 2.0f * M_PI;
    }

    agent_orientations[idx] = nearest_orientation + 1; // Out-of-bounds write
}
