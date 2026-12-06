// task: Initialize pBest positions (float) for MOPSO with current positions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos        - Current positions of particles (float pointer)
//         pBest      - Best known positions so far (float pointer)
//         nParticles - Number of particles in the swarm (int)
// launch: 1D grid, nParticles blocks

extern "C" __global__ void kernel_entry(float* pos, float* pBest, int nParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nParticles) {
        // Remove the sync point here to introduce a WAR race
        pBest[idx] = pos[idx];
    }
}
