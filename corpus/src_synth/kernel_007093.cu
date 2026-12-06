// task: Compute time-dependent correlation functions for velocity autocorrelation (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, float* result, int num_timesteps, int num_atoms) {
    int atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= num_atoms) return;

    long long timestep_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (timestep_idx >= num_timesteps) return;

    float velocity = velocities[atom_idx * num_timesteps + timestep_idx];
    __shared__ float shared_velocity[256];
    shared_velocity[threadIdx.x] = velocity;
    __syncthreads();

    for (int delay = 0; delay < num_timesteps - timestep_idx; ++delay) {
        if (threadIdx.x == delay) {
            result[atom_idx * (num_timesteps - timestep_idx) + delay] = shared_velocity[delay];
        }
    }
}
