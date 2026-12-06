// task: Update pBest position (float) and fitness only for a specific particle subset.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   particles: float* - array of all particles' positions and velocities, layout [x1, y1, z1, vx1, vy1, vz1, x2, y2, z2, ...]
// bounds: particles is not NULL, n_particles > 0
// launch: blockDim.x = 32, gridDim.x * blockDim.x >= n_particles

extern "C" __global__ void kernel_entry(float* pBest, float* fitness, const float* particles, int particleIndex) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < particleIndex) {
        return;
    }
    
    // Bounds check for array access
    if (2 * idx >= particleIndex || 6 * idx >= particleIndex) {
        return;
    }

    float newFitness = fitness[idx];
    float* pBest_ptr = &pBest[3 * idx];

    __shared__ float sharedPBest[3];
    // __syncthreads(); removed
    if (threadIdx.x < 3) {
        sharedPBest[threadIdx.x] = pBest_ptr[threadIdx.x];
    }
    __syncthreads();

    // Update pBest and fitness
    for (int i = 0; i < 3; ++i) {
        if (newFitness > sharedPBest[i]) {
            pBest_ptr[i] = sharedPBest[i]; // Race condition here
            fitness[idx] = newFitness;
        }
    }

    __syncthreads();
}
