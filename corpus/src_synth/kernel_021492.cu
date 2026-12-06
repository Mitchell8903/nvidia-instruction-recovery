// task: Calculate float attraction to food (F_i) and distraction from enemy (E_i)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: food positions [in], e: enemy positions [in], x: agent positions [in], 
//        F: output attraction to food [out], E: output distraction from enemy [out],
//        n_food: number of food items, n_enemies: number of enemies, n_agents: number of agents
// bounds: f and e are 2D arrays with shape (n_food, 3) and (n_enemies, 3), x is a 1D array with length n_agents,
//        F and E are 1D arrays with length n_agents
// launch: grid-stride loop over agents, block size can be any positive integer

__device__ float distance(float3 p1, float3 p2) {
    return sqrtf((p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z));
}

extern "C" __global__ void kernel_entry(float3* f, float3* e, float* x, float* F, float* E, int n_food, int n_enemies, int n_agents) {
    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_id >= n_agents) {
        return;
    }

    float3 pos_x = {x[3 * agent_id], x[3 * agent_id + 1], x[3 * agent_id + 2]};
    F[agent_id] = 0.0f;
    E[agent_id] = 0.0f;

    for (int i = 0; i < n_food; ++i) {
        float d_f = distance(pos_x, f[i]);
        if (d_f > 0.0f) {
            F[agent_id] += 1.0f / d_f;
        }
    }

    // Removed __syncthreads() here
    for (int i = 0; i < n_enemies; ++i) {
        float d_e = distance(pos_x, e[i]);
        if (d_e > 0.0f) {
            E[agent_id] -= 1.0f / d_e;
        }
    }
}
