// task: Update `float` bond strength between `int` agents based on interaction event (global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* bond_strengths - [out] Array of bond strengths to be updated
//         int* agent_ids1     - [in]  First set of agent IDs participating in interactions
//         int* agent_ids2     - [in]  Second set of agent IDs participating in interactions
//         float* interaction_forces - [in] Forces affecting the bond strength update
// bounds: agent_ids1 and agent_ids2 must be within the range of valid indices for bond_strengths
// launch: Grid stride loop, agents are globally indexed

__device__ void update_bond_strength(float& current_strength, float new_force) {
    // WAW data race vulnerability injected here:
    current_strength = new_force;  // Replaced atomicAdd with non-atomic write
}

extern "C" __global__ void kernel_entry(float* bond_strengths, int* agent_ids1, int* agent_ids2, float* interaction_forces) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index < agent_ids1[0]) {
        update_bond_strength(bond_strengths[agent_ids1[global_index]], interaction_forces[global_index]);
        update_bond_strength(bond_strengths[agent_ids2[global_index]], -interaction_forces[global_index]);
    }
}
