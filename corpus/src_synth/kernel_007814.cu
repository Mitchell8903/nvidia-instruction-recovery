// task: Initialize particle properties (position, velocity, mass, density) from a distribution (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   posDist(float): distribution for position,
//         velDist(float): distribution for velocity,
//         massDist(float): distribution for mass,
//         densDist(float): distribution for density,
// bounds: grid size is 1D, particles are indexed from 0 to N-1
// launch: gridDim.x = ceil(N / blockDim.x)
extern "C" __global__ void kernel_entry(float* positions, float* velocities, 
                                        float* masses, float* densities, 
                                        int N, float posDist, float velDist, 
                                        float massDist, float densDist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check
    if (idx <= N) {  // Original was: if (idx >= N) return;

        positions[idx] = posDist;
        velocities[idx] = velDist;
        masses[idx] = massDist;
        densities[idx] = densDist;
    }
}
