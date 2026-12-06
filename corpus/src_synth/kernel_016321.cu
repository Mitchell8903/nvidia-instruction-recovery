// task: Apply a force to an agent based on fluid drag (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *forces - output forces array
//         const float *velocities - input velocities array
//         const float density - fluid density
//         const float viscosity - fluid viscosity
//         const int num_agents - number of agents
// bounds: num_agents > 0, forces and velocities are valid pointers
// launch: num_blocks = (num_agents + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float *forces, const float *velocities, const float density, const float viscosity, const int num_agents) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    // Calculate drag force
    float velocity_magnitude = velocities[4 * agent_id];
    float drag_coefficient = 0.5f; // Example value, adjust as needed
    float drag_force_magnitude = -drag_coefficient * density * viscosity * velocity_magnitude * velocity_magnitude / (2.0f * drag_coefficient);
    float drag_force_x = drag_force_magnitude * velocities[4 * agent_id + 1] / velocity_magnitude;
    float drag_force_y = drag_force_magnitude * velocities[4 * agent_id + 2] / velocity_magnitude;
    float drag_force_z = drag_force_magnitude * velocities[4 * agent_id + 3] / velocity_magnitude;

    // Apply drag force to forces array
    forces[4 * agent_id + 1] += drag_force_x;
    forces[4 * agent_id + 2] += drag_force_y;
    forces[4 * agent_id + 3] += drag_force_z;
}
