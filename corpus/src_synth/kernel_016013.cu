// task: Calculate velocity divergence in spherical coordinates (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double divergence(double r1, double r2, double v_r, double v_theta, double v_phi) {
    const double dr = r2 - r1;
    const double dtheta = 1.0; // Assuming theta is a fixed angle for simplicity
    const double dphi = 1.0;   // Assuming phi is a fixed angle for simplicity

    return (v_r / r1 * dr + v_theta * dtheta + v_phi * dphi) / (dr * dtheta * dphi);
}

extern "C" __global__ void kernel_entry(double* output, double* velocities_r, double* velocities_theta, double* velocities_phi, int num_points) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        const double r1 = idx == 0 ? 1.0 : idx; // Assuming r starts at 1.0 and increases linearly
        const double r2 = idx == num_points - 1 ? 1.0 : idx + 1;

        output[idx] = divergence(r1, r2, velocities_r[idx], velocities_theta[idx], velocities_phi[idx]);
    }
}
