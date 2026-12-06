// task: Integrate particle positions using Leapfrog method (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: pointer to particle positions (x, y, z)
// bounds: pos is allocated with enough space for all particles and 3 floats per position
// launch: grid size should be (n / 256 + 1) * block size, where n is the number of particles

extern "C" __global__ void kernel_entry(float* pos, float dt, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Leapfrog integration
    const int i = idx * 3;
    float x = pos[i];
    float y = pos[i + 1];
    float z = pos[i + 2];

    // Update position
    pos[i] += pos[i + 6] * dt; // assume momentum is stored at pos[i+3], pos[i+4], pos[i+5]
    pos[i + 1] += pos[i + 7] * dt;
    pos[i + 2] += pos[i + 8] * dt;

    __syncthreads();
}
