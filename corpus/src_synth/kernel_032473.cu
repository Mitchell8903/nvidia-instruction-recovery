// task: Lennard-Jones force calculation (float, neighbor list, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (3N float) - positions of all particles
//         vel (3N float) - velocities of all particles
//         force (3N float) - output forces on all particles
//         neighborList (int[2*N]) - neighbor list in [id, count] pairs
//         numParticles (int) - number of particles
// bounds: pos and vel are aligned to 16 bytes; force is aligned to 32 bytes
// launch:<<<numBlocks, blockSize>>>() where numBlocks = (numParticles + 255) / 256

__device__ float distance(float x0, float y0, float z0, float x1, float y1, float z1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dz = z1 - z0;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

__device__ void updateForce(float* pos, float* force, int id, int neighborId) {
    float x0 = pos[id * 3];
    float y0 = pos[id * 3 + 1];
    float z0 = pos[id * 3 + 2];

    float x1 = pos[neighborId * 3];
    float y1 = pos[neighborId * 3 + 1];
    float z1 = pos[neighborId * 3 + 2];

    float r = distance(x0, y0, z0, x1, y1, z1);
    if (r > 0.0f) {
        float dr = 1.0f / (r * r * r);
        force[id * 3] += (x1 - x0) * dr;
        force[id * 3 + 1] += (y1 - y0) * dr;
        force[id * 3 + 2] += (z1 - z0) * dr;
    }
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, float* force, int* neighborList, int numParticles) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= numParticles) return;

    int count = neighborList[id * 2 + 1];
    for (int i = 0; i <= count; ++i) { // OOB WRITE HERE
        updateForce(pos, force, id, neighborList[id * 2 + 2 + i]);
    }
}
