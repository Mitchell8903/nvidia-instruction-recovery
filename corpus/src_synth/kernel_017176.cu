// task: Generate contact impulses for restitution (float relative_normal_vel, float restitution_coeff, float mass)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_impulse(float relative_normal_vel, float restitution_coeff) {
    return -restitution_coeff * relative_normal_vel;
}

extern "C" __global__ void kernel_entry(float* impulses, const float* relative_normal_vels, const float* restitution_coeffs, int num_contacts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_contacts) {
        float impulse = compute_impulse(relative_normal_vels[idx], restitution_coeffs[idx]);
        // WAW data race vulnerability: plain write instead of atomic
        impulses[idx] = impulse;  // Non-atomic write
        impulses[idx] = impulse * 2.0f;  // Another non-atomic write to the same address
    }
}
