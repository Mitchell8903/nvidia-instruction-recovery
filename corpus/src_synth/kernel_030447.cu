// task: PIC apply external B-field to particles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* particles - input/output array of particle positions and velocities
// bounds: particles is at least size 3*nParticles
// launch: nParticles = num threads, one block

extern "C" __global__ void kernel_entry(float* particles) {
    const int nParticles = blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= nParticles) return;

    // Apply B-field (simplified example)
    float bField[3] = {0.1f, 0.2f, 0.3f};
    particles[idx*6 + 3] = bField[0];  // WAW race here
    particles[idx*6 + 4] = bField[1];
    particles[idx*6 + 5] = bField[2];

    __syncthreads();
}
