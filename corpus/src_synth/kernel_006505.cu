// task: SPH density accumulation with atomic adds for ghost particles (float, periodic).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions(float*): particle positions in 3D
// bounds: 0 <= pos_idx < num_particles
// launch: 1 block of 256 threads per grid; gridsize = ceil(num_particles / 256)

extern "C" __global__ void kernel_entry(float* positions, int num_particles) {
    const int tid = threadIdx.x;
    const int pos_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (pos_idx >= num_particles) return;

    float x = positions[pos_idx * 3];
    float y = positions[pos_idx * 3 + 1];
    float z = positions[pos_idx * 3 + 2];

    // Apply periodic boundary conditions
    x -= floor(x / 1.0f) * 1.0f;
    y -= floor(y / 1.0f) * 1.0f;
    z -= floor(z / 1.0f) * 1.0f;

    // Accumulate density for ghost particles using atomic adds
    extern __shared__ float shared_density[];
    int s_idx = tid % blockDim.x;
    shared_density[s_idx] = 0.0f;

    // Compute density contribution for nearby particles
    for (int other_idx = pos_idx - 256; other_idx < pos_idx + 257; ++other_idx) {
        if (other_idx >= num_particles || other_idx == pos_idx) continue;
        
        float dx = x - positions[other_idx * 3];
        float dy = y - positions[other_idx * 3 + 1];
        float dz = z - positions[other_idx * 3 + 2];

        // Apply periodic boundary conditions
        dx -= floor(dx / 1.0f) * 1.0f;
        dy -= floor(dy / 1.0f) * 1.0f;
        dz -= floor(dz / 1.0f) * 1.0f;

        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist > 0.5f) continue; // Skip distant particles

        shared_density[s_idx] += 1.0f;
    }

    __syncthreads(); // Removed to create RAW race

    // Accumulate densities from shared memory
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (s_idx < offset) {
            shared_density[s_idx] += shared_density[s_idx + offset];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(&positions[pos_idx * 3], shared_density[0]);
    }
}
