// task: Compute the interaction energy between a solvent and solute using explicit solvation (double, sum pair potentials)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   solvent_positions (float): positions of solvent particles [N_solvent * 3]
//        solute_position (float): position of solute particle
//        sigma_solvent (float): Lennard-Jones parameter for solvent
//        epsilon_solvent (float): Lennard-Jones parameter for solvent
//        N_solvent (int): number of solvent particles
// bounds: N_solvent > 0, solvent_positions[i*3..i*3+2] is a valid float position vector
// launch: gridDim.x * blockDim.x >= N_solvent

extern "C" __global__ void kernel_entry(const float* solvent_positions, const float* solute_position, float sigma_solvent, float epsilon_solvent, int N_solvent) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_solvent) return;

    float x_solvent = solvent_positions[idx * 3];
    float y_solvent = solvent_positions[idx * 3 + 1];
    float z_solvent = solvent_positions[idx * 3 + 2];

    float dx = solute_position[0] - x_solvent;
    float dy = solute_position[1] - y_solvent;
    float dz = solute_position[2] - z_solvent;

    float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > 0) {
        float sigma_over_r6 = sigma_solvent / pow(r2, 3);
        float energy = epsilon_solvent * (sigma_over_r6 * sigma_over_r6 - 1.0f);
        // Assuming reduction is handled outside the kernel

        // Injected WAW data race
        atomicAdd((float*)solvent_positions + idx * 3, 0.0f); // Change from atomicAdd to non-atomic write
    }
}
