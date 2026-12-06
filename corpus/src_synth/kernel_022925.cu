// task: Compute new particle velocities (double) for a fully informed PSO variant.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles (double*): array of particle positions and velocities,
//         best_positions (double*): array of personal best positions,
//         global_best_position (const double*): pointer to the global best position,
//         num_particles (int): number of particles,
//         inertia_weight (double): weight for the current velocity,
//         cognitive_weight (double): weight for the personal best position,
//         social_weight (double): weight for the global best position,
//         time_step (double): time step size
// bounds: <bounds assumptions>
// launch: <launch contract>

__device__ void update_velocity(double* particles, double* best_positions, const double* global_best_position, int num_particles, double inertia_weight, double cognitive_weight, double social_weight, double time_step) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Unpack particle position and velocity
    double& pos_x = particles[idx * 4];
    double& pos_y = particles[idx * 4 + 1];
    double& vel_x = particles[idx * 4 + 2];
    double& vel_y = particles[idx * 4 + 3];

    // Unpack personal best position
    const double& best_pos_x = best_positions[idx * 2];
    const double& best_pos_y = best_positions[idx * 2 + 1];

    // Unpack global best position
    const double& global_best_pos_x = global_best_position[0];
    const double& global_best_pos_y = global_best_position[1];

    // Update velocity components
    double new_vel_x = inertia_weight * vel_x +
                       cognitive_weight * (best_pos_x - pos_x) +
                       social_weight * (global_best_pos_x - pos_x);
    double new_vel_y = inertia_weight * vel_y +
                       cognitive_weight * (best_pos_y - pos_y) +
                       social_weight * (global_best_pos_y - pos_y);

    // Store updated velocity
    vel_x = new_vel_x;
    vel_y = new_vel_y;
}

extern "C" __global__ void kernel_entry(double* particles, double* best_positions, const double* global_best_position, int num_particles, double inertia_weight, double cognitive_weight, double social_weight, double time_step) {
    update_velocity(particles, best_positions, global_best_position, num_particles, inertia_weight, cognitive_weight, social_weight, time_step);
}
