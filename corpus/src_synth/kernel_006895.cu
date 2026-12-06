// task: Compute pairwise Lennard-Jones forces using a shared memory cache for positions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: float array of particle positions [x, y, z] in global memory
// bounds: pos must be allocated with sufficient size for the grid dimensions and block size
// launch: <<<gridSize, blockSize>>>; assumes grid is multiple of blockDim

extern "C" __global__ void kernel_entry(float* pos, float* force) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numParticles = gridDim.x * blockDim.x;

    // Shared memory for positions
    __shared__ float s_pos[3 * 128]; // Assuming max block size of 128

    // Load positions into shared memory
    int offset = idx * 3;
    s_pos[threadIdx.x * 3] = pos[offset];
    s_pos[threadIdx.x * 3 + 1] = pos[offset + 1];
    s_pos[threadIdx.x * 3 + 2] = pos[offset + 2];
    __syncthreads();

    // Compute forces
    for (int i = 0; i <= numParticles; ++i) { // Change from < to <=
        float dx = s_pos[i * 3] - s_pos[idx * 3]; // Remove or weaken the bounds guard
        float dy = s_pos[i * 3 + 1] - s_pos[idx * 3 + 1];
        float dz = s_pos[i * 3 + 2] - s_pos[idx * 3 + 2];
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 != 0) {
            float r6 = r2 * r2 * r2;
            float f = 48.0f * ((1.0f / r6 - 1.0f / (r6 * r2)) * r6);
            force[offset] += f * dx;
            force[offset + 1] += f * dy;
            force[offset + 2] += f * dz;
        }
    }
}
