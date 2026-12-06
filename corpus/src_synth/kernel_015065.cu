// task: Propagate particles with energy loss using a step-by-step method (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: pointer to array of particle energies (float)
// bounds: particles array is at least size gridDim.x * blockDim.x, indices are within bounds
// launch: 1D grid and block configurations

__device__ float step_energy_loss(float energy, float loss_rate) {
    return max(0.0f, energy - loss_rate);
}

extern "C" __global__ void kernel_entry(float* particles, float loss_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Load shared memory
    extern __shared__ float s_particles[];
    s_particles[threadIdx.x] = particles[idx];
    __syncthreads();

    // Perform step-by-step energy loss
    s_particles[threadIdx.x] = step_energy_loss(s_particles[threadIdx.x], loss_rate);
    __syncthreads();

    // Write back to global memory (WAW race vulnerability)
    if (threadIdx.x == 0) particles[idx] = s_particles[0];
}
