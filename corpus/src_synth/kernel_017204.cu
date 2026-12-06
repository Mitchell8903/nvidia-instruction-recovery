// task: Calculate pressure for SPH particles (float density, float rest_density, float stiffness_k)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_pressure: output array for calculated pressures, 
//         d_density: input array of densities,
//         d_restDensity: scalar value representing rest density,
//         d_stiffnessK: scalar value representing stiffness constant,
// bounds: Positive grid/block sizes.
// launch: Kernel expects equal number of threads in x and y dimensions.

extern "C" __global__ void kernel_entry(float* d_pressure, const float* d_density, float d_restDensity, float d_stiffnessK) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    __shared__ float shared_densities[256];
    shared_densities[threadIdx.x] = d_density[idx];
    // Removed __syncthreads() here to introduce the race
    // __syncthreads();

    float pressure = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        if (i != threadIdx.x) {
            float diff = shared_densities[i] - shared_densities[threadIdx.x];
            pressure += d_stiffnessK * diff * diff;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        d_pressure[idx] = pressure;
    }
}
