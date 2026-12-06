// task: Update force-directed graph layout positions (Barnes-Hut approximation) (float2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions (float2), velocities (float2), masses (float), forces (float2), tree_data (char*), num_nodes (int)
// bounds: positions, velocities, and forces are initialized; tree_data is valid; 0 <= i < num_nodes
// launch: grid-stride loop over num_nodes

extern "C" __global__ void kernel_entry(float2* positions, float2* velocities, float* masses, float2* forces, char* tree_data, int num_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    // Compute force using Barnes-Hut approximation
    float2 force_sum = make_float2(0.0f, 0.0f);
    for (int j = 0; j < num_nodes; ++j) {
        if (j == idx) continue;

        float dx = positions[j].x - positions[idx].x;
        float dy = positions[j].y - positions[idx].y;
        float dist2 = dx * dx + dy * dy;
        if (dist2 > 0.0f) {
            float dist = sqrt(dist2);
            float f = masses[j] / dist2;
            force_sum.x += f * dx;
            force_sum.y += f * dy;
        }
    }

    __syncthreads(); // Missing sync here to introduce the race

    forces[idx].x = force_sum.x;
    forces[idx].y = force_sum.y;
}
