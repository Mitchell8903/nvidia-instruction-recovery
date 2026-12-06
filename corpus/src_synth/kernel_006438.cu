// task: Update particle states in a Boltzmann transport equation solver (double, collision term evaluation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_particleStates - input/output array of particle states
// bounds: gridSize * blockSize must be <= number of particles
// launch: gridDim.x * blockDim.x must equal number of particles
extern "C" __global__ void kernel_entry(double* d_particleStates) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= (long long)gridDim.x * blockDim.x) {
        return;
    }

    // Bounds check
    if (idx < 0 || idx >= (long long)gridDim.x * blockDim.x) {
        return;
    }

    // Example: Update particle state with a simple collision term
    double newState = d_particleStates[idx] * 1.5; // Simplified example

    __syncthreads();

    d_particleStates[idx] = newState + threadIdx.x; // WAW race here

    __syncthreads();
}
