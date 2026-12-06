// task: Perform a molecular dynamics simulation with rigid constraints (double, RATTLE/SHAKE algorithm step)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(double* pos, double* vel, const double* mass, const double* constraint_mat, const double* constraint_rhs, int num_particles, int max_iterations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    __shared__ double shared_pos[3];
    __shared__ double shared_vel[3];

    shared_pos[0] = pos[idx * 3 + 0];
    shared_pos[1] = pos[idx * 3 + 1];
    shared_pos[2] = pos[idx * 3 + 2];

    shared_vel[0] = vel[idx * 3 + 0];
    shared_vel[1] = vel[idx * 3 + 1];
    shared_vel[2] = vel[idx * 3 + 2];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    double constraint_force[3] = {0.0, 0.0, 0.0};

    for (int iter = 0; iter < max_iterations; ++iter) {
        double r12[3];
        double dr12_norm;

        // Compute distances and forces between particles
        for (int j = 0; j < num_particles; ++j) {
            if (j != idx) {
                r12[0] = shared_pos[0] - pos[j * 3 + 0];
                r12[1] = shared_pos[1] - pos[j * 3 + 1];
                r12[2] = shared_pos[2] - pos[j * 3 + 2];

                dr12_norm = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);

                double force = constraint_mat[idx * num_particles + j] / (mass[idx] * mass[j]);
                double dr12_norm_inv = 1.0 / dr12_norm;
                constraint_force[0] += force * r12[0] * dr12_norm_inv;
                constraint_force[1] += force * r12[1] * dr12_norm_inv;
                constraint_force[2] += force * r12[2] * dr12_norm_inv;
            }
        }

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        // Update velocities and positions
        shared_vel[0] -= 0.5 * constraint_force[0] / mass[idx];
        shared_vel[1] -= 0.5 * constraint_force[1] / mass[idx];
        shared_vel[2] -= 0.5 * constraint_force[2] / mass[idx];

        pos[idx * 3 + 0] = shared_pos[0] + shared_vel[0];
        pos[idx * 3 + 1] = shared_pos[1] + shared_vel[1];
        pos[idx * 3 + 2] = shared_pos[2] + shared_vel[2];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        for (int j = 0; j < num_particles; ++j) {
            if (j != idx) {
                r12[0] = shared_pos[0] - pos[j * 3 + 0];
                r12[1] = shared_pos[1] - pos[j * 3 + 1];
                r12[2] = shared_pos[2] - pos[j * 3 + 2];

                dr12_norm = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);

                double force = constraint_mat[idx * num_particles + j] / (mass[idx] * mass[j]);
                double dr12_norm_inv = 1.0 / dr12_norm;
                constraint_force[0] += force * r12[0] * dr12_norm_inv;
                constraint_force[1] += force * r12[1] * dr12_norm_inv;
                constraint_force[2] += force * r12[2] * dr12_norm_inv;
            }
        }

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        shared_vel[0] -= 0.5 * constraint_force[0] / mass[idx];
        shared_vel[1] -= 0.5 * constraint_force[1] / mass[idx];
        shared_vel[2] -= 0.5 * constraint_force[2] / mass[idx];

        pos[idx * 3 + 0] = shared_pos[0] + shared_vel[0];
        pos[idx * 3 + 1] = shared_pos[1] + shared_vel[1];
        pos[idx * 3 + 2] = shared_pos[2] + shared_vel[2];

        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }

    vel[idx * 3 + 0] = shared_vel[0];
    vel[idx * 3 + 1] = shared_vel[1];
    vel[idx * 3 + 2] = shared_vel[2];
}
