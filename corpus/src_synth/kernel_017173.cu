// task: Pre-solve constraint parameters (effective mass, bias velocity) (float relative_vel, normal_impulse_mag, friction_mag)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* effective_mass, float* bias_velocity, float relative_vel, float normal_impulse_mag, float friction_mag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for shared memory access
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float sm_effective_mass[256];
    __shared__ float sm_bias_velocity[256];

    // Initialize shared memory before reading
    sm_effective_mass[threadIdx.x] = 0.0f;
    sm_bias_velocity[threadIdx.x] = 0.0f;

    // Compute effective mass and bias velocity
    float new_eff_mass = relative_vel / normal_impulse_mag;
    float new_bias_vel = -relative_vel * friction_mag;

    // Synchronize threads in the block before writing
    __syncthreads();

    // Write to shared memory
    sm_effective_mass[threadIdx.x] = new_eff_mass;
    sm_bias_velocity[threadIdx.x] = new_bias_vel;

    // Copy results back to global memory
    effective_mass[idx] = sm_effective_mass[threadIdx.x];
    bias_velocity[idx] = sm_bias_velocity[threadIdx.x];
}
