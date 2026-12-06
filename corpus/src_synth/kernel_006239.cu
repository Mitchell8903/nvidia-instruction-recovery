// task: Calculate viscosity forces for SPH (float, `f_visc_i = sum_j m_j (mu_i + mu_j) / (rho_i + rho_j) (v_j - v_i) grad W_ij`)
// injection_type: safe

// args:   f_visc_i: output viscosity force vector for particle i, pos_i: position of particle i, vel_i: velocity of particle i, mass_i: mass of particle i, rho_i: density of particle i, mu_i: viscosity coefficient of particle i, pos_j: positions of all particles, vel_j: velocities of all particles, mass_j: masses of all particles, rho_j: densities of all particles, mu_j: viscosity coefficients of all particles, W_ij: gradient weight function between i and j, N: total number of particles
// bounds: N > 0, 0 <= i < N, 0 <= j < N
// launch: Grid-stride loop over i, shared memory for pos_i, vel_i, mass_i, rho_i, mu_i

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* f_visc_i, const float* pos_i, const float* vel_i, const float* mass_i, const float* rho_i, const float* mu_i, const float* pos_j, const float* vel_j, const float* mass_j, const float* rho_j, const float* mu_j, const float* W_ij, int N) {
    __shared__ float s_pos[3];
    __shared__ float s_vel[3];
    __shared__ float s_mass;
    __shared__ float s_rho;
    __shared__ float s_mu;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Load data into shared memory
    if (threadIdx.x == 0) {
        for (int d = 0; d < 3; ++d) {
            s_pos[d] = pos_i[i * 3 + d];
            s_vel[d] = vel_i[i * 3 + d];
        }
        s_mass = mass_i[i];
        s_rho = rho_i[i];
        s_mu = mu_i[i];
    }
    __syncthreads();

    float f_visc[3] = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < N; ++j) {
        if (i == j) continue;

        // Compute vector from i to j
        float dx = pos_j[j * 3] - s_pos[0];
        float dy = pos_j[j * 3 + 1] - s_pos[1];
        float dz = pos_j[j * 3 + 2] - s_pos[2];

        // Compute distance squared
        float dist_sq = dx * dx + dy * dy + dz * dz;

        if (dist_sq > 0.0f) {
            float dist = __fsqrt_rn(dist_sq);
            float factor = mass_j[j] * (s_mu + mu_j[j]) / (s_rho + rho_j[j]);
            float Wij = W_ij[j];
            float Wij_dx = Wij * dx;
            float Wij_dy = Wij * dy;
            float Wij_dz = Wij * dz;

            f_visc[0] += factor * Wij_dx * (vel_j[j * 3] - s_vel[0]);
            f_visc[1] += factor * Wij_dy * (vel_j[j * 3 + 1] - s_vel[1]);
            f_visc[2] += factor * Wij_dz * (vel_j[j * 3 + 2] - s_vel[2]);
        }
    }

    // Write result back to global memory
    for (int d = 0; d < 3; ++d) {
        f_visc_i[i * 3 + d] = f_visc[d];
    }
}
