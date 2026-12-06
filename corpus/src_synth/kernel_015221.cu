// task: Generate `float` initial velocity perturbations for cosmology using Zel'dovich approximation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridDim.x - number of particles in x direction
// bounds: particles are indexed from 0 to (gridDim.x * blockDim.x) - 1
// launch: gridDim.x must be a power of 2 for optimal performance

__device__ float zeldovich_perturbation(long long idx, int L, float a) {
    float k = M_PI / L;
    return sin(k * idx);
}

extern "C" __global__ void kernel_entry(int* particles, int gridDim_x, float L, float a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim_x * blockDim.x) {
        particles[idx] = static_cast<int>(zeldovich_perturbation(idx, L, a));
    }
}
