// task: Fused pheromone update (evaporation, deposition, clamping) for one edge (MMAS, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* pheromones,
    const float* distances,
    const float evaporation_rate,
    const float deposition_rate,
    const int edge_index,
    const int node_count)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Ensure we don't access out of bounds
    if (tid < node_count && bid == 0) {
        long long idx = ((long long)edge_index * node_count + tid);
        float& pheromone = pheromones[idx];
        float distance = distances[tid];

        // Evaporation
        pheromone *= (1.0f - evaporation_rate);

        // Deposition
        if (distance != 0.0f) {
            pheromone += deposition_rate / distance;
        }

        // No barrier here

        // Clamp to positive values
        if (pheromone < 0.0f) {
            pheromone = 0.0f;
        }
    }
}
