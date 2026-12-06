// task: Fused Coulomb and Lennard-Jones force calculation (float, shared memory).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x1, y1, z1, charge1 - coordinates and charge of particle 1
//         x2, y2, z2, charge2 - coordinates and charge of particle 2
//         dist_sq - squared distance between the particles
// bounds: none
// launch: grid size 1x1, block size 1x1

__device__ float coulomb_force(float charge1, float charge2, float dist_sq) {
    const float k_e = 8.98755e9f; // Coulomb's constant in N*m^2/C^2
    return (k_e * charge1 * charge2) / dist_sq;
}

__device__ float lennard_jones_force(float dist_sq) {
    const float sigma = 3.405f; // Lennard-Jones parameter for carbon in nm
    const float epsilon = 0.09648f; // Lennard-Jones parameter for carbon in eV
    const float r6 = sigma * sigma * sigma * sigma * sigma * sigma;
    return (4 * epsilon) * ((r6 * r6 / dist_sq - r6)) / dist_sq;
}

extern "C" __global__ void kernel_entry(float x1, float y1, float z1, float charge1,
                                       float x2, float y2, float z2, float charge2,
                                       float* force_x, float* force_y, float* force_z) {
    int idx = threadIdx.x;

    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float dist_sq = dx * dx + dy * dy + dz * dz;

    if (dist_sq == 0.0f) {
        force_x[idx] = 0.0f;
        force_y[idx] = 0.0f;
        force_z[idx] = 0.0f;
        return;
    }

    float coulomb = coulomb_force(charge1, charge2, dist_sq);
    float lennard_jones = lennard_jones_force(dist_sq);

    // Injected vulnerability: missing __syncthreads() before read phase
    force_x[idx] = (coulomb + lennard_jones) * dx / dist_sq;
    force_y[idx] = (coulomb + lennard_jones) * dy / dist_sq;
    force_z[idx] = (coulomb + lennard_jones) * dz / dist_sq;
}
