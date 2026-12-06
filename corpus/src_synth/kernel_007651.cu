// task: Compute average density for a region of particles (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pParticles: pointer to array of particle densities (float)
// bounds: N particles, each with density at position [0..N-1]
// launch: 1D grid, N threads per block

extern "C" __global__ void kernel_entry(float* pParticles) {
    int tid = threadIdx.x;
    float myDensity = pParticles[tid];

    // Initialize shared memory
    extern __shared__ float s_densities[];
    s_densities[tid] = myDensity;

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_densities[tid] += s_densities[tid + stride];
        }
    }

    __syncthreads(); // Removed barrier

    if (tid == 0) {
        pParticles[blockIdx.x] = s_densities[0];
    }
}
